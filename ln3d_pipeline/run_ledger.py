"""
Cross-run registries: which (DrugBank ID, UniProt ID) pairs have already been
attempted (run_ledger.csv) or already uploaded (uploaded_registry.csv).

Both are flat CSVs keyed by pair_key(ligand_id, target_id), read fully
into memory and rewritten on save — the pipeline is expected to run at most
a handful of concurrent pipeline invocations (each an independent SLURM
dependency chain), and a CSV in the low tens of thousands of rows is trivial
to load/save wholesale. If this ever needs finer-grained concurrent writes,
that's a sign the registry has outgrown a flat file, not a sign to add
ad hoc locking here.
"""

import csv
import os
import tempfile
from pathlib import Path
from typing import Dict, Iterable, Optional

from ln3d_pipeline.schema import (
    LIGAND_ID_COLUMN,
    TARGET_ID_COLUMN,
    canonicalize_headings,
    pair_key,
)

# Terminal statuses a pair can reach in run_ledger.csv. Anything not in this
# set (e.g. a pair mid-run) is not yet settled and should not be excluded
# from a new pipeline run by filtering rule #5.
#
# FAILED_PREDICTION is deliberately absent. It means boltz skipped that one
# case inside an otherwise-successful batch, which can be a transient GPU
# out-of-memory as easily as a permanently unusable input -- the skip log
# does not say which. Leaving it unsettled means a later run gets to try it
# again, while the row still records what happened.
TERMINAL_STATUSES = {
    "SUCCESS",
    "PERMANENT_FAIL_BAD_INPUT",
    "PERMANENT_FAIL_OOM",
    "PERMANENT_FAIL_OTHER",
    "PERMANENT_FAIL_MAX_ROUNDS",
    "FILTERED_OUT",
    "FAILED_MSA_PRECOMPUTE",
    "PERMANENT_FAIL_HISTORICAL",
}


class PairRegistry:
    """A flat, pair-keyed CSV registry: one row per (Ligand ID, Target ID)."""

    def __init__(self, path: Path, fieldnames: Iterable[str]):
        self.path = Path(path)
        self.fieldnames = list(fieldnames)
        self._rows: Dict[str, dict] = {}
        if self.path.exists():
            with open(self.path, newline="") as f:
                reader = csv.DictReader(f)
                # A registry written by the earlier DrugBank-specific pipeline
                # has "DrugBank ID"/"UniProt ID" headings. Fold them to the
                # canonical names on the way in: save() writes only canonical
                # headings, so without this an older file would silently come
                # back with both id columns blank.
                renames = canonicalize_headings(reader.fieldnames or [])
                for row in reader:
                    self._rows[row["pair_key"]] = {
                        renames.get(key, key): value for key, value in row.items()
                    }

    def get(self, ligand_id: str, target_id: str) -> Optional[dict]:
        return self._rows.get(pair_key(ligand_id, target_id))

    def set(self, ligand_id: str, target_id: str, **fields) -> None:
        """Insert or overwrite the row for this pair with the given fields."""
        key = pair_key(ligand_id, target_id)
        row = {"pair_key": key, LIGAND_ID_COLUMN: ligand_id, TARGET_ID_COLUMN: target_id}
        row.update({k: fields.get(k, "") for k in self.fieldnames if k not in row})
        row.update(fields)
        self._rows[key] = row

    def __contains__(self, pair) -> bool:
        ligand_id, target_id = pair
        return pair_key(ligand_id, target_id) in self._rows

    def save(self) -> None:
        """Replace the registry on disk, atomically.

        Written to a sibling and renamed rather than rewritten in place:
        ``os.replace`` is atomic within a filesystem, so an interruption --
        a kill, a full filesystem, an exhausted inode quota -- leaves the
        *previous* file untouched. Rewriting in place would leave a shorter
        but perfectly valid CSV, and every pair past the cut would silently
        read as "never attempted" on the next run.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        all_fields = ["pair_key", LIGAND_ID_COLUMN, TARGET_ID_COLUMN] + [
            f for f in self.fieldnames if f not in ("pair_key", LIGAND_ID_COLUMN, TARGET_ID_COLUMN)
        ]
        # Same directory, so the rename cannot cross a filesystem boundary.
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.path.parent), prefix=f".{self.path.name}.", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=all_fields)
                writer.writeheader()
                for row in self._rows.values():
                    writer.writerow({k: row.get(k, "") for k in all_fields})
                # The rename is only as durable as the bytes behind it.
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.path)
        except BaseException:
            # Including KeyboardInterrupt and SystemExit: a half-written
            # temp file left in the state directory would be read as a
            # stray by anything globbing it.
            tmp_path.unlink(missing_ok=True)
            raise

    def __len__(self) -> int:
        return len(self._rows)


class RunLedger(PairRegistry):
    """
    run_ledger.csv: terminal status of every (DrugBank ID, UniProt ID) pair
    this pipeline has ever attempted, across every run.

    Columns: pair_key, DrugBank ID, UniProt ID, status, reason, round,
    cif_path, run_id.
    """

    FIELDS = ["status", "reason", "round", "cif_path", "run_id"]

    def __init__(self, path: Path):
        super().__init__(path, self.FIELDS)

    def is_settled(self, ligand_id: str, target_id: str) -> bool:
        """True if this pair has already reached a terminal status in a
        previous run (used by filtering rule #5 to skip re-attempting it)."""
        row = self.get(ligand_id, target_id)
        return bool(row) and row.get("status") in TERMINAL_STATUSES


class UploadRegistry(PairRegistry):
    """
    uploaded_registry.csv: every (DrugBank ID, UniProt ID) pair already
    uploaded to the public server, across every run.

    Columns: pair_key, DrugBank ID, UniProt ID, remote_id, uploaded_at,
    status, run_id.
    """

    FIELDS = ["remote_id", "uploaded_at", "status", "run_id"]

    def __init__(self, path: Path):
        super().__init__(path, self.FIELDS)

    def is_uploaded(self, ligand_id: str, target_id: str) -> bool:
        row = self.get(ligand_id, target_id)
        return bool(row) and row.get("status") == "SUCCESS"
