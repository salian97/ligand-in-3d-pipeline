#!/usr/bin/env python3
"""Sweep an entire Boltz-2 farm's out_dir, reclaiming disposable per-batch
cache (processed/ entries for already-completed cases, lightning_logs/,
msa/) left behind by batches that crashed before their own single_case.sh
cleanup step could run - typically from a disk-quota error mid-write.

This is the backlog-clearing counterpart to the defensive sweep
MetaFarmIntegration.create_batch_case_script now runs automatically before
every new batch attempt (see drugbank_pipeline/framework/cleanup_batch_cache.py for
the shared, conservative safety rules both use - in short: any case with
both a structure and an affinity result gets consolidated into RESULTS/
before anything of its is deleted, and only lightning_logs/ and msa/ are
ever deleted unconditionally; nothing that might still be needed to finish
a pending case is ever touched).

Defaults to a dry run. Pass --execute to actually delete anything or write
rescued rows.

Run it with -m from the repository root, not by file path: executing a
script by path puts its own directory (scripts/) at the front of sys.path
rather than the repository root, so `import drugbank_pipeline` would fail.

Usage:
    python -m scripts.cleanup_boltz_cache --out-dir /path/to/out_dir --results-dir /path/to/farm/RESULTS
    python -m scripts.cleanup_boltz_cache --out-dir /path/to/out_dir --results-dir /path/to/farm/RESULTS --execute
"""

import argparse
import sys
from pathlib import Path

from drugbank_pipeline.framework.cleanup_batch_cache import already_consolidated_stems, sweep_batch
from drugbank_pipeline.framework.cleanup_source_yamls import sweep_source_yamls


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True, type=Path, help="Farm's shared --out_dir (contains boltz_results_<subdir>/ directories)")
    parser.add_argument("--results-dir", required=True, type=Path, help="Farm's RESULTS/ directory")
    parser.add_argument(
        "--write-results-csv", type=Path, default=None,
        help="Where to append any newly-rescued rows (default: <results-dir>/results.cleanup_sweep.csv)",
    )
    parser.add_argument(
        "--yaml-dir", type=Path, default=None,
        help="Root of the farm's yamls/ tree. If given, also comprehensively re-verifies "
             "(independently of the CSV) every fully-consolidated case's structure+affinity "
             "output and deletes ITS SOURCE YAML - see cleanup_source_yamls.py. Omit to leave "
             "source YAMLs untouched (only cache is swept).",
    )
    parser.add_argument("--execute", action="store_true", help="Actually delete/write; without this, only reports what would happen")
    args = parser.parse_args()

    if not args.out_dir.is_dir():
        parser.error(f"--out-dir does not exist: {args.out_dir}")
    if not args.results_dir.is_dir():
        parser.error(f"--results-dir does not exist: {args.results_dir}")

    write_results_csv = args.write_results_csv or (args.results_dir / "results.cleanup_sweep.csv")
    dry_run = not args.execute

    batch_dirs = sorted(p for p in args.out_dir.iterdir() if p.is_dir() and p.name.startswith("boltz_results_"))
    if not batch_dirs:
        print(f"No boltz_results_* directories found under {args.out_dir}")
        return 0

    verb = "Scanning (dry run)" if dry_run else "Sweeping"
    print(f"{verb} {len(batch_dirs)} batch director{'y' if len(batch_dirs) == 1 else 'ies'} under {args.out_dir}\n")

    # Computed once: every stem lives under exactly one batch's predictions/, so a
    # snapshot taken before the sweep starts is valid for every batch in this run
    # (avoids re-reading every results.*.csv once per batch directory).
    already = already_consolidated_stems(args.results_dir)

    totals = {"rescued": 0, "lightning_logs_removed": 0, "msa_removed": 0, "inodes_freed": 0, "bytes_freed": 0}
    for batch_dir in batch_dirs:
        subdir_name = batch_dir.name[len("boltz_results_"):]
        stats = sweep_batch(args.out_dir, subdir_name, args.results_dir, write_results_csv, dry_run=dry_run, already_consolidated=already)
        if stats["rescued"] or stats["lightning_logs_removed"] or stats["msa_removed"]:
            print(
                f"  {subdir_name}: rescued={stats['rescued']} "
                f"lightning_logs={'y' if stats['lightning_logs_removed'] else 'n'} "
                f"msa={'y' if stats['msa_removed'] else 'n'} "
                f"({stats['inodes_freed']} files, {stats['bytes_freed'] / 1e6:.1f} MB)"
            )
        totals["rescued"] += stats["rescued"]
        totals["lightning_logs_removed"] += int(stats["lightning_logs_removed"])
        totals["msa_removed"] += int(stats["msa_removed"])
        totals["inodes_freed"] += stats["inodes_freed"]
        totals["bytes_freed"] += stats["bytes_freed"]

    print(
        f"\n{'Would rescue' if dry_run else 'Rescued'} {totals['rescued']} case(s) into {write_results_csv}\n"
        f"{'Would remove' if dry_run else 'Removed'} lightning_logs/ from {totals['lightning_logs_removed']} batch(es), "
        f"msa/ from {totals['msa_removed']} batch(es)\n"
        f"{'Would free' if dry_run else 'Freed'} {totals['inodes_freed']} files / {totals['bytes_freed'] / 1e9:.2f} GB"
    )
    if dry_run:
        print("\nThis was a dry run - nothing was deleted or written. Pass --execute to apply.")

    if args.yaml_dir is not None:
        print(f"\n{'Scanning' if dry_run else 'Sweeping'} source YAMLs under {args.yaml_dir}\n")
        yaml_stats = sweep_source_yamls(args.results_dir, args.yaml_dir, dry_run=dry_run)
        print(
            f"{'Would delete' if dry_run else 'Deleted'} {yaml_stats['deleted']} source YAML file(s) "
            f"({yaml_stats['bytes_freed'] / 1e6:.1f} MB)\n"
            f"Already gone: {yaml_stats['already_gone']}\n"
            f"Failed re-verification (left in place): {yaml_stats['failed_verification']}\n"
            f"Unparseable cif_path (left in place): {yaml_stats['unparseable_path']}"
        )
        if dry_run:
            print("\nThis was a dry run - nothing was deleted. Pass --execute to apply.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
