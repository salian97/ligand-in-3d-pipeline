"""
Structure quality assessment over a finished run (paper section 2.10).

Runs after consolidation, against `<run_dir>/consolidated/structures/`. Needs no
GPU, no Slurm allocation and no network, because every structure it assesses
is already on disk -- which is what makes this stage cheap enough to re-run
freely, and why it is a separate stage rather than bolted onto Stage D.

    python -m ln3d_pipeline.validate --run-dir <RUN_DIR>
    python -m ln3d_pipeline.validate --run-dir <RUN_DIR> --reference-dir refs/

Each structure is routed to the validators that apply to its `Ligand Type`;
see ln3d_pipeline/connectors/validators.py for why that routing matters. A
tool that is not installed, does not apply, or fails on one structure is
recorded as a note against that row rather than stopping the run -- every
structure is either assessed or explained, the same contract the rest of the
pipeline holds to.

DockQ additionally needs an experimental counterpart. Supply `--reference-dir`
holding files named `<Ligand ID>_<Target ID>.cif` or `.pdb`; rows without one
record that and carry on.
"""

import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ln3d_pipeline import aggregate
from ln3d_pipeline.connectors import VALIDATORS
from ln3d_pipeline.connectors.base import ValidationSkipped
from ln3d_pipeline.schema import (
    LIGAND_ID_COLUMN,
    LIGAND_TYPE_COLUMN,
    TARGET_ID_COLUMN,
)

#: Written for every structure, before the per-tool columns.
BASE_COLUMNS = [LIGAND_ID_COLUMN, TARGET_ID_COLUMN, LIGAND_TYPE_COLUMN, "structure"]

#: Written after them: which tools ran, and anything that stopped one.
TRAILING_COLUMNS = ["validators_run", "notes"]


def validation_columns(tool_names: Sequence[str]) -> List[str]:
    """Every column the chosen validators contribute, in registry order."""
    columns: List[str] = []
    for name in tool_names:
        for column in VALIDATORS[name].columns:
            if column not in columns:
                columns.append(column)
    return columns


def find_reference(reference_dir, ligand_id: str, target_id: str) -> str:
    """The experimental counterpart for a pair, if one was supplied."""
    if not reference_dir:
        return ""
    for suffix in (".cif", ".pdb"):
        candidate = Path(reference_dir) / f"{ligand_id}_{target_id}{suffix}"
        if candidate.is_file():
            return str(candidate)
    return ""


def _assess_one(ligand_id, target_id, ligand_type, structure, reference, tool_names):
    """Assess one structure with every applicable validator.

    A module-level function taking only picklable arguments, because it is
    the unit of work handed to a multiprocessing pool.
    """
    row = {
        LIGAND_ID_COLUMN: ligand_id,
        TARGET_ID_COLUMN: target_id,
        LIGAND_TYPE_COLUMN: ligand_type,
        "structure": structure,
    }
    ran: List[str] = []
    notes: List[str] = []

    applicable = [
        name for name in tool_names if VALIDATORS[name].applies_to(ligand_type)
    ]
    if not applicable:
        row["validators_run"] = ""
        row["notes"] = ""
        return row

    try:
        # Every validator here is a third-party tool that takes a path, so an
        # aggregated structure is extracted once per case -- inside the worker,
        # so the extra files on disk at any moment are bounded by the pool
        # size rather than by the number of structures.
        with aggregate.as_file(structure) as path:
            for name in applicable:
                validator = VALIDATORS[name]
                if not validator.availability().installed:
                    notes.append(f"{name}: not installed")
                    continue
                try:
                    row.update(validator.validate(str(path), {"reference_structure": reference}))
                    ran.append(name)
                except ValidationSkipped as reason:
                    # Declined, not failed: the tool correctly judged that it
                    # has nothing to say about this structure.
                    notes.append(f"{name}: {reason}")
                except Exception as exc:  # one bad structure must not end the stage
                    notes.append(f"{name}: {type(exc).__name__}: {exc}"[:200])
    except Exception as exc:  # unreachable structure: report it, do not crash
        notes.append(f"structure unavailable: {type(exc).__name__}: {exc}"[:200])

    row["validators_run"] = ";".join(ran)
    row["notes"] = "; ".join(notes)
    return row


def worker_count(requested: Optional[int] = None) -> int:
    """How many processes to assess structures across.

    Mirrors ln3d_pipeline.conformers: the job's allocation inside a job, and
    a single process outside one, so this can never load a login node.
    """
    if requested is not None:
        return max(1, int(requested))
    allocated = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocated and allocated.isdigit():
        return max(1, int(allocated))
    return 1


def pending_structures(run_dir: Path, reference_dir=None) -> List[tuple]:
    """Every consolidated structure, with the metadata needed to assess it."""
    results_csv = Path(run_dir) / "consolidated" / "final_results.csv"
    if not results_csv.is_file():
        raise FileNotFoundError(
            f"{results_csv} not found -- run Stage D (consolidate_and_qa) first."
        )

    work = []
    with open(results_csv, newline="") as handle:
        for row in csv.DictReader(handle):
            # Not tested for existence here: with aggregation on, the column
            # is a container locator and there is no file to test. The check
            # that matters happens in the worker, which has to open the
            # structure anyway -- and a `is_file()` here would silently drop
            # every structure of an aggregated run while reporting success.
            structure = (row.get("cif_path") or "").strip()
            if not structure:
                continue
            ligand_id = row.get(LIGAND_ID_COLUMN, "")
            target_id = row.get(TARGET_ID_COLUMN, "")
            work.append((
                ligand_id,
                target_id,
                (row.get(LIGAND_TYPE_COLUMN) or "").strip(),
                structure,
                find_reference(reference_dir, ligand_id, target_id),
            ))
    return work


def summarize(rows: Sequence[dict], tool_names: Sequence[str]) -> dict:
    """Counts for the stage's stats file."""
    per_tool = {name: 0 for name in tool_names}
    for row in rows:
        for name in (row.get("validators_run") or "").split(";"):
            if name in per_tool:
                per_tool[name] += 1
    return {
        "n_structures": len(rows),
        "n_with_notes": sum(1 for row in rows if row.get("notes")),
        "by_validator": per_tool,
    }


def run(
    run_dir: Path,
    *,
    reference_dir=None,
    tools: Optional[Sequence[str]] = None,
    workers: Optional[int] = None,
) -> dict:
    """Assess every consolidated structure. Returns summary counts."""
    run_dir = Path(run_dir)
    tool_names = list(tools) if tools else list(VALIDATORS)
    unknown = [name for name in tool_names if name not in VALIDATORS]
    if unknown:
        raise ValueError(
            f"unknown validator(s): {', '.join(unknown)}. "
            f"Available: {', '.join(VALIDATORS)}"
        )

    work = pending_structures(run_dir, reference_dir)
    jobs = [(*item, tool_names) for item in work]

    if not jobs:
        rows: List[dict] = []
    else:
        n_workers = min(worker_count(workers), len(jobs))
        if n_workers == 1:
            rows = [_assess_one(*job) for job in jobs]
        else:
            with Pool(n_workers) as pool:
                rows = pool.starmap(_assess_one, jobs, chunksize=1)

    out_path = run_dir / "consolidated" / "validation.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = BASE_COLUMNS + validation_columns(tool_names) + TRAILING_COLUMNS
    with open(out_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})

    stats = summarize(rows, tool_names)
    stats["validation_csv"] = str(out_path)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument(
        "--reference-dir", type=Path, default=None,
        help="Directory of experimental structures named <Ligand ID>_<Target ID>.cif "
             "or .pdb, for DockQ",
    )
    parser.add_argument(
        "--tools", default=None,
        help=f"Comma-separated subset to run. Available: {', '.join(VALIDATORS)}",
    )
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    stats = run(
        args.run_dir,
        reference_dir=args.reference_dir,
        tools=[t.strip() for t in args.tools.split(",")] if args.tools else None,
        workers=args.workers,
    )
    print(json.dumps(stats, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
