"""
Safely reclaim disposable Boltz-2 cache for one batch directory, without
ever risking real result data.

Background: a batch-mode farm (see MetaFarmIntegration.create_batch_case_script)
normally deletes a batch's `processed/`, `lightning_logs/`, and `msa/`
directories itself, in single_case.sh, right after every YAML file in that
batch has been individually consolidated. But if `boltz predict` itself (or
an individual consolidation write) dies mid-batch - most commonly from a
disk-quota error - that cleanup step never runs, and the batch's cache is
orphaned. Because a full scratch quota makes every new batch crash the same
way, this compounds: quota pressure causes crashes, crashes skip cleanup,
skipped cleanup worsens quota pressure.

This module is the shared fix, used two ways:
1. Defensively, called by single_case.sh itself right before each batch
   attempt, to sweep up any cache orphaned by a *previous* crashed attempt
   on that same subdir before trying again.
2. In bulk, via the repo-root `cleanup_boltz_cache.py`, to sweep an entire
   farm's out_dir and clear an already-accumulated backlog.

What it does, conservatively:
- Rescue pass: for every case under predictions/ that has BOTH a structure
  (.cif) and an affinity JSON, but is not yet recorded in any
  RESULTS/results.*.csv, consolidate it right now (writes the CSV row,
  deletes that case's own files and processed/ entry - see
  consolidate_case_result.consolidate_one). This recovers work that
  finished successfully before a crash prevented its own consolidation
  from ever running, rather than just deleting it.
- Unconditional cleanup: lightning_logs/ and msa/ are always safe to
  delete wholesale, regardless of any case's status - nothing needed to
  resume a case lives in either.
- Anything else under processed/ is left alone. A case not caught by the
  rescue pass may genuinely be mid-flight (structure done, affinity still
  pending) or never attempted; deleting its processed/ entry - especially
  pre_affinity_*.npz - would make it unrecoverable rather than just
  re-doable, so this script never touches it.

Usage:
    python -m ln3d_pipeline.framework.cleanup_batch_cache \\
        --out-dir /path/to/shared/out_dir \\
        --subdir-name 000000 \\
        --results-dir /path/to/farm/RESULTS \\
        --write-results-csv /path/to/farm/RESULTS/results.$METAJOB_ID.csv
    python -m ln3d_pipeline.framework.cleanup_batch_cache ... --dry-run
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

try:
    from ..aggregate import FILES
    from .consolidate_case_result import consolidate_one
except ImportError:
    # single_case.sh (see MetaFarmIntegration.create_batch_case_script)
    # invokes this file by absolute path, not `-m ln3d_pipeline.framework....`
    # (a real farm job's environment has no reason to put this project on
    # PYTHONPATH -- see consolidate_case_result.py's own docstring for the
    # full rationale) -- which means the relative import above fails with
    # "attempted relative import with no known parent package". Fall back
    # to a plain same-directory import in that case.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from consolidate_case_result import consolidate_one
    from ln3d_pipeline.aggregate import FILES


def already_consolidated_stems(results_dir: Path) -> set:
    """Union of the 'case' column across every RESULTS/results.*.csv seen so far."""
    stems = set()
    for csv_path in sorted(Path(results_dir).glob("results.*.csv")):
        try:
            with csv_path.open() as f:
                for row in csv.DictReader(f):
                    if row.get("case"):
                        stems.add(row["case"])
        except OSError:
            continue  # a CSV mid-write elsewhere; just skip it this pass
    return stems


def _dir_stats(d: Path) -> tuple:
    """(file_count, total_bytes) for everything under d, for dry-run reporting."""
    n_files = n_bytes = 0
    for p in d.rglob("*"):
        if p.is_file():
            n_files += 1
            try:
                n_bytes += p.stat().st_size
            except OSError:
                pass
    return n_files, n_bytes


def sweep_batch(out_dir, subdir_name: str, results_dir, write_results_csv, dry_run: bool = False, already_consolidated: set = None, structures=None, output_format: str = FILES) -> dict:
    """Sweep one boltz_results_<subdir_name> directory. Returns stats for reporting.

    already_consolidated: precomputed already_consolidated_stems(results_dir) result,
    for bulk callers sweeping many batches - each stem lives under exactly one batch's
    predictions/, so a single snapshot taken before the sweep starts is correct (nothing
    rescued earlier in the same sweep can also appear in a later batch). Defaults to
    None, computing it fresh here, for single-batch callers (e.g. the defensive sweep
    single_case.sh runs before each batch attempt).

    structures/output_format: where a rescued case's structure goes, matching
    whatever the farm itself was configured with. They also decide what an
    *already*-consolidated stem directory means: without aggregation it holds
    the .cif the run is keeping on purpose, and with aggregation it is a
    leftover from a consolidation that was interrupted between deleting the
    structure and deleting its record. Those leftovers are small and rare but
    they never go away on their own, and at 400,000 cases a rare leak is
    still thousands of inodes.
    """
    stats = {
        "rescued": 0,
        "leftovers_removed": 0,
        "lightning_logs_removed": False,
        "msa_removed": False,
        "inodes_freed": 0,
        "bytes_freed": 0,
    }
    aggregating = bool(structures) and output_format != FILES
    batch_root = Path(out_dir) / f"boltz_results_{subdir_name}"
    if not batch_root.is_dir():
        return stats

    predictions_dir = batch_root / "predictions"
    if predictions_dir.is_dir():
        already = already_consolidated if already_consolidated is not None else already_consolidated_stems(results_dir)
        for stem_dir in sorted(predictions_dir.iterdir()):
            if not stem_dir.is_dir():
                continue
            stem = stem_dir.name
            if stem in already:
                if aggregating:
                    n_files, n_bytes = _dir_stats(stem_dir)
                    stats["leftovers_removed"] += 1
                    stats["inodes_freed"] += n_files + 1  # the directory too
                    stats["bytes_freed"] += n_bytes
                    if not dry_run:
                        shutil.rmtree(stem_dir, ignore_errors=True)
                continue
            if dry_run:
                cif_candidates = sorted(stem_dir.glob(f"{stem}_model_*.cif"))
                affinity_path = stem_dir / f"affinity_{stem}.json"
                if cif_candidates and affinity_path.is_file():
                    stats["rescued"] += 1
                continue
            if consolidate_one(
                out_dir, subdir_name, stem, write_results_csv,
                structures=structures, output_format=output_format,
            ) == 0:
                stats["rescued"] += 1

    for name in ("lightning_logs", "msa"):
        d = batch_root / name
        if d.is_dir():
            n_files, n_bytes = _dir_stats(d)
            if n_files or any(d.iterdir()):
                stats[f"{name}_removed"] = True
                stats["inodes_freed"] += n_files
                stats["bytes_freed"] += n_bytes
                if not dry_run:
                    shutil.rmtree(d)

    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True, help="The --out_dir passed to boltz predict")
    parser.add_argument("--subdir-name", required=True, help="Name of the batch directory (out_dir/boltz_results_<subdir-name>/...)")
    parser.add_argument("--results-dir", required=True, help="Farm's RESULTS/ directory (read every results.*.csv here to know what's already consolidated)")
    parser.add_argument("--write-results-csv", required=True, help="CSV to append any newly-rescued rows to")
    parser.add_argument("--dry-run", action="store_true", help="Report what would happen without deleting or writing anything")
    parser.add_argument("--structures", default=None, help="Container a rescued structure goes into; must match the farm's own setting")
    parser.add_argument("--output-format", default=FILES, help="sqlite, zip or files (default: files, i.e. no aggregation)")
    args = parser.parse_args()

    stats = sweep_batch(
        args.out_dir, args.subdir_name, args.results_dir, args.write_results_csv,
        dry_run=args.dry_run, structures=args.structures, output_format=args.output_format,
    )
    verb = "would rescue" if args.dry_run else "rescued"
    print(
        f"{args.subdir_name}: {verb} {stats['rescued']} case(s); "
        f"leftovers={stats['leftovers_removed']} "
        f"lightning_logs={'yes' if stats['lightning_logs_removed'] else 'no'} "
        f"msa={'yes' if stats['msa_removed'] else 'no'} "
        f"({stats['inodes_freed']} files, {stats['bytes_freed']} bytes {'would be' if args.dry_run else ''} freed)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
