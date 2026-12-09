"""
Combine every per-metajob RESULTS/results.*.csv (and skipped.*.log) from a
farm directory into one final table.

Results are logged per-metajob rather than to one shared file across all
concurrent GPU jobs, to avoid interleaved/corrupted writes from many
processes appending at once (see consolidate_case_result.py and
MetaFarmIntegration.create_batch_case_script). This script is the other
half of that: run it once the farm has finished (or periodically, on a
still-running farm, to check progress) to get one combined CSV covering
every case consolidated so far.

Deliberately dedupes by case (keeping the best row per case) rather than
just concatenating: an earlier version of consolidate_case_result.py could
write a row with blank affinity fields for a case whose affinity computation
hadn't finished yet, and a later, corrected run for that same case (after
its .cif was deleted to force a full redo) can produce a second, complete
row. The per-metajob CSVs are treated as an append-only historical log and
are never rewritten in place to remove the stale row - this script is where
that gets resolved, by preferring a row with a non-blank affinity_pred_value
over one without, for any case that appears more than once.

Usage:
    python -m ln3d_pipeline.framework.combine_results /path/to/farm_dir
    python -m ln3d_pipeline.framework.combine_results /path/to/farm_dir --output all_results.csv
"""

import argparse
import csv
import sys
from pathlib import Path


def _is_better(candidate: dict, current: dict) -> bool:
    """True if candidate should replace current as the row kept for a case."""
    candidate_has_affinity = candidate.get("affinity_pred_value", "") not in ("", None)
    current_has_affinity = current.get("affinity_pred_value", "") not in ("", None)
    if candidate_has_affinity != current_has_affinity:
        return candidate_has_affinity  # prefer the one with real affinity data
    return True  # otherwise prefer the most-recently-seen row


def combine_results(farm_dir: Path, output_path: Path) -> int:
    results_dir = farm_dir / "RESULTS"
    csv_files = sorted(results_dir.glob("results.*.csv"))
    if not csv_files:
        print(f"No RESULTS/results.*.csv files found in {results_dir}")
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # The union of every file's columns, in first-seen order, rather than
    # whichever set the first file happened to have. A run resumed after an
    # upgrade has metajobs of both vintages, and taking the first file's
    # header would drop any column the newer ones added -- including
    # `subdir`, without which cleanup_source_yamls cannot find a single
    # source YAML to delete once structures live in a container.
    fieldnames: list = []
    seen_fields = set()
    best_by_case: dict = {}
    n_rows_seen = 0
    n_duplicates = 0
    for csv_path in csv_files:
        with open(csv_path, newline="") as in_f:
            reader = csv.DictReader(in_f)
            for name in reader.fieldnames or []:
                if name not in seen_fields:
                    seen_fields.add(name)
                    fieldnames.append(name)
            for row in reader:
                n_rows_seen += 1
                case = row["case"]
                # Guard against any column drift between per-metajob files
                # (e.g. an older/newer version of consolidate_case_result.py)
                normalized = {k: (v if v is not None else "") for k, v in row.items()}
                if case in best_by_case:
                    n_duplicates += 1
                    if _is_better(normalized, best_by_case[case]):
                        best_by_case[case] = normalized
                else:
                    best_by_case[case] = normalized

    with open(output_path, "w", newline="") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        writer.writeheader()
        for row in best_by_case.values():
            # Normalised here, not when the row was read: a column a later
            # file introduces is not yet in `fieldnames` while the earlier
            # files are being read.
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    n_rows = len(best_by_case)
    print(
        f"Combined {len(csv_files)} per-metajob CSVs into {output_path} "
        f"({n_rows} unique cases, {n_rows_seen} rows seen, {n_duplicates} duplicates resolved)"
    )
    return n_rows


def combine_skipped(farm_dir: Path, output_path: Path) -> int:
    results_dir = farm_dir / "RESULTS"
    log_files = sorted(results_dir.glob("skipped.*.log"))
    if not log_files:
        return 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(output_path, "w") as out_f:
        for log_path in log_files:
            with open(log_path) as in_f:
                for line in in_f:
                    out_f.write(line)
                    n += 1

    print(f"Combined {len(log_files)} skipped-case logs into {output_path} ({n} entries)")
    return n


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("farm_dir", help="Farm directory containing RESULTS/")
    parser.add_argument("--output", default=None, help="Combined CSV output path (default: <farm_dir>/RESULTS/combined_results.csv)")
    parser.add_argument("--skipped-output", default=None, help="Combined skipped-case log path (default: <farm_dir>/RESULTS/combined_skipped.log)")
    args = parser.parse_args()

    farm_dir = Path(args.farm_dir)
    output_path = Path(args.output) if args.output else farm_dir / "RESULTS" / "combined_results.csv"
    skipped_output_path = Path(args.skipped_output) if args.skipped_output else farm_dir / "RESULTS" / "combined_skipped.log"

    combine_results(farm_dir, output_path)
    combine_skipped(farm_dir, skipped_output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
