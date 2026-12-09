#!/usr/bin/env python3
"""Sweep an entire Boltz-2 farm's out_dir, reclaiming disposable per-batch
cache (processed/ entries for already-completed cases, lightning_logs/,
msa/) left behind by batches that crashed before their own single_case.sh
cleanup step could run - typically from a disk-quota error mid-write.

This is the backlog-clearing counterpart to the defensive sweep
MetaFarmIntegration.create_batch_case_script runs before every new batch
attempt (see ln3d_pipeline/framework/cleanup_batch_cache.py for the shared
rules both use: any case with both a structure and an affinity result gets
consolidated into RESULTS/ before anything of its is deleted, and only
lightning_logs/ and msa/ are ever deleted unconditionally).

*** Do not run this against a farm that is still running. ***

An earlier version of this paragraph claimed "nothing that might still be
needed to finish a pending case is ever touched". That was wrong, and a
real farm proved it on 2026-12-09 (run buga-test-20261209-132817):
consolidating a case deletes its pre_affinity_<stem>.npz, and a batch
already in flight then skips that case's structure - its predictions/
directory still exists - runs the affinity pass anyway because the JSON is
gone, opens the npz that is no longer there, and dies outside any handler,
taking every other case in that batch with it.

The in-pipeline sweep now protects against this by skipping the stems of
the batch it is about to run (--skip-stems-in). This script has no such
knowledge: it sweeps every batch directory under an out_dir, so it refuses
to --execute while any case has yet to report a status, which is the best
available signal that something may still be live. --force overrides.

Defaults to a dry run. Pass --execute to actually delete anything or write
rescued rows.

Run it with -m from the repository root, not by file path: executing a
script by path puts its own directory (scripts/) at the front of sys.path
rather than the repository root, so `import ln3d_pipeline` would fail.

Usage:
    python -m scripts.cleanup_boltz_cache --out-dir /path/to/out_dir --results-dir /path/to/farm/RESULTS
    python -m scripts.cleanup_boltz_cache --out-dir /path/to/out_dir --results-dir /path/to/farm/RESULTS --execute
"""

import argparse
import sys
from pathlib import Path

from ln3d_pipeline.framework.cleanup_batch_cache import already_consolidated_stems, sweep_batch
from ln3d_pipeline.framework.cleanup_source_yamls import sweep_source_yamls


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
    parser.add_argument(
        "--force", action="store_true",
        help="Sweep even though the farm has cases that never reported a status. "
             "Only correct when you know nothing is running: see the warning in this "
             "script's description.",
    )
    args = parser.parse_args()

    if not args.out_dir.is_dir():
        parser.error(f"--out-dir does not exist: {args.out_dir}")
    if not args.results_dir.is_dir():
        parser.error(f"--results-dir does not exist: {args.results_dir}")

    # Refuse to sweep a farm that may still be running. Consolidating a case
    # deletes its pre_affinity_<stem>.npz, and a batch currently in flight
    # will then skip that case's structure (its predictions/ directory
    # exists), run the affinity pass anyway, open the npz that is no longer
    # there, and die -- taking every other case in that batch with it.
    #
    # A case with no STATUSES entry has not reported, which means either
    # still-running or abandoned. This cannot tell those apart, so it stops
    # and lets a human say which. --force is the override.
    if args.execute and not args.force:
        farm_dir = args.results_dir.parent
        if (farm_dir / "table.dat").is_file():
            from ln3d_pipeline.framework.farm_status import summarize

            unreported = [c for c in summarize(str(farm_dir)) if c.reason == "NOT_RUN"]
            if unreported:
                parser.error(
                    f"{len(unreported)} of this farm's cases have never reported a status, "
                    f"so it may still be running. Sweeping now can kill a live batch "
                    f"(see this script's description). Wait for the farm to finish, or "
                    f"pass --force if you know it is idle."
                )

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
