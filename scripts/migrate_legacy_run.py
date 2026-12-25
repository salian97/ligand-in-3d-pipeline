"""
One-time migration: seed run_ledger.csv from the historical
03-06-2026-boltz2-run, so its already-settled (DrugBank ID, UniProt ID)
pairs are never recomputed by a new pipeline run.

That run was not a single pass, and no one file records its final outcome.
It has to be reconstructed from three sources, applied oldest to newest so
that later evidence overrides earlier:

1. `run_output/03-06-2026-boltz2-run-log.xlsx` (2026-06-16) -- the main
   pass over all 18,932 pairs, written by that run's own generateRunLog.py.
   Its successes were archived into 03-06-2026-results.tar.gz and never
   extracted as loose CIFs, so they have no cif_path.
2. `run_output/serag_errors_no_period-run-log.xlsx` (2026-06-26) -- the
   first resubmission of 4,962 of the main pass's failures.
3. The consolidated directory itself (2026-07-28) -- one `<ligand>_<target>.cif`
   per recovered pair. Later resubmission rounds ran through July and were
   never written up in any log, so **a file on disk is the only record that
   they happened** and is therefore the strongest evidence available.

Seeding from source 2 alone -- which this script used to do -- recorded
1,765 pairs as permanently failed when their structure was sitting on disk,
and left the main pass's 12,782 successes out of the ledger entirely, so a
new run would have recomputed every one of them.

Headings differ between the logs (`DrugBank_ID` in one, `DrugBank ID` in the
other). Both fold to the canonical `Ligand ID` via ln3d_pipeline.schema, so
neither spelling needs special-casing here.

Does not move, copy, or delete any of the historical run's data (2.1GB
consolidated dir, 50GB results archive) -- SUCCESS rows just point their
cif_path at the existing, un-moved consolidated location.

Usage:
    python -m scripts.migrate_legacy_run \\
        --legacy-run-dir /path/to/03-06-2026-boltz2-run
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.run_ledger import RunLedger
from ln3d_pipeline.schema import (
    LIGAND_ID_COLUMN,
    TARGET_ID_COLUMN,
    canonicalize_headings,
)

RUN_ID = "03-06-2026-boltz2-run"

#: Run logs oldest first, so a later one overrides an earlier one for any
#: pair they both mention.
DEFAULT_RUN_LOGS = [
    "run_output/03-06-2026-boltz2-run-log.xlsx",
    "run_output/serag_errors_no_period-run-log.xlsx",
]

#: Where the main pass's successful structures went. They were never
#: extracted, so their ledger rows carry no cif_path and say so instead.
RESULTS_ARCHIVE = "03-06-2026-results.tar.gz"


def _error_column(frame: pd.DataFrame) -> str:
    for candidate in ("Error Details", "Error_Details"):
        if candidate in frame.columns:
            return candidate
    return ""


def read_run_log(path: Path) -> dict:
    """{(ligand_id, target_id): (status, reason)} from one run-log xlsx."""
    frame = pd.read_excel(path)
    # Refused rather than guessed at when two headings fold to one column,
    # and named, like the mismatch reported just below: this reads a file
    # the operator chose off disk, so the path is the useful part.
    try:
        renames = canonicalize_headings(frame.columns)
    except ValueError as error:
        raise SystemExit(f"{path}: {error}") from error
    frame = frame.rename(columns=renames)

    missing = [c for c in (LIGAND_ID_COLUMN, TARGET_ID_COLUMN) if c not in frame.columns]
    if missing or "Status" not in frame.columns:
        raise SystemExit(
            f"{path} is not a per-pair run log: expected {LIGAND_ID_COLUMN}, "
            f"{TARGET_ID_COLUMN} and Status columns, found {list(frame.columns)[:8]}."
        )

    error_column = _error_column(frame)
    outcomes = {}
    for _, row in frame.iterrows():
        pair = (str(row[LIGAND_ID_COLUMN]).strip(), str(row[TARGET_ID_COLUMN]).strip())
        status = str(row["Status"]).strip().upper()
        reason = str(row[error_column]) if error_column else ""
        outcomes[pair] = (status, "" if reason == "nan" else reason)
    return outcomes


def consolidated_pairs(consolidated_path: Path) -> dict:
    """{(ligand_id, target_id): cif_path} for every consolidated structure."""
    found = {}
    for cif in consolidated_path.glob("*.cif"):
        ligand_id, _, target_id = cif.stem.partition("_")
        if ligand_id and target_id:
            found[(ligand_id, target_id)] = cif
    return found


def run(legacy_run_dir: Path, run_logs: list, consolidated_dir: str) -> None:
    legacy_run_dir = Path(legacy_run_dir)
    consolidated_path = legacy_run_dir / consolidated_dir

    # Oldest log first; each later one overwrites pairs it also covers.
    outcomes = {}
    for relative in run_logs:
        log_path = legacy_run_dir / relative
        if not log_path.is_file():
            raise SystemExit(f"Run log not found: {log_path}")
        outcomes.update(read_run_log(log_path))

    on_disk = consolidated_pairs(consolidated_path)
    recovered_after_logs = {p for p in on_disk if outcomes.get(p, ("", ""))[0] != "SUCCESS"}
    success_without_cif = {
        p for p, (status, _) in outcomes.items() if status == "SUCCESS" and p not in on_disk
    }

    ledger = RunLedger(cluster_settings.RUN_LEDGER_PATH)
    counts = {"SUCCESS": 0, "PERMANENT_FAIL_HISTORICAL": 0}
    n_already_present = 0

    for (ligand_id, target_id), (status, reason) in outcomes.items():
        if ledger.get(ligand_id, target_id) is not None:
            n_already_present += 1
            continue

        cif = on_disk.get((ligand_id, target_id))
        if cif is not None:
            ledger.set(
                ligand_id, target_id,
                status="SUCCESS", reason="", round="",
                cif_path=str(cif), run_id=RUN_ID,
            )
            counts["SUCCESS"] += 1
        elif status == "SUCCESS":
            ledger.set(
                ligand_id, target_id,
                status="SUCCESS",
                reason=f"structure archived in {RESULTS_ARCHIVE}, not extracted",
                round="", cif_path="", run_id=RUN_ID,
            )
            counts["SUCCESS"] += 1
        else:
            ledger.set(
                ligand_id, target_id,
                status="PERMANENT_FAIL_HISTORICAL", reason=reason,
                round="", cif_path="", run_id=RUN_ID,
            )
            counts["PERMANENT_FAIL_HISTORICAL"] += 1

    ledger.save()

    print(f"Seeded {cluster_settings.RUN_LEDGER_PATH} from {len(outcomes)} attempted pairs:")
    print(f"  SUCCESS                   {counts['SUCCESS']:>6}")
    print(f"  PERMANENT_FAIL_HISTORICAL {counts['PERMANENT_FAIL_HISTORICAL']:>6}")
    print(f"  already present, untouched{n_already_present:>6}")
    print()
    print(f"  of the successes, {len(on_disk):>6} have a consolidated CIF on disk")
    print(f"                    {len(success_without_cif):>6} are archived in {RESULTS_ARCHIVE} only")
    print(f"  {len(recovered_after_logs)} pairs had no log recording a success but do have a CIF,")
    print("  i.e. they were recovered by a resubmission round that was never written up.")
    print()
    print(
        "Pairs still needing a real rerun are the PERMANENT_FAIL_HISTORICAL rows; "
        "feed them through bin/submit_pipeline.sh as a fresh CSV -- this script only "
        "records history, it doesn't resubmit anything."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--legacy-run-dir", required=True, type=Path)
    parser.add_argument(
        "--run-log-xlsx", action="append", dest="run_logs", default=None,
        help="Per-pair run log, relative to --legacy-run-dir. Repeatable; "
             "give them oldest first. Defaults to this run's two logs.",
    )
    parser.add_argument("--consolidated-dir", default="03-06-2026-boltz2-consolidated")
    args = parser.parse_args()
    run(args.legacy_run_dir, args.run_logs or DEFAULT_RUN_LOGS, args.consolidated_dir)


if __name__ == "__main__":
    sys.exit(main())
