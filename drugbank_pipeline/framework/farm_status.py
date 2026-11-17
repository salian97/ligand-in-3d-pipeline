"""
Summarize meta-farm run outcomes for a Boltz-2 farm.

Reads table.dat and STATUSES/status.* from a farm directory (as produced by
MetaFarmIntegration and populated by single_case.sh) and reports, per case,
whether it succeeded, failed (and why), or never ran.

Usage:
    python -m drugbank_pipeline.framework.farm_status boltz2_farm/
    python -m drugbank_pipeline.framework.farm_status boltz2_farm/ --list --failed-only
    python -m drugbank_pipeline.framework.farm_status boltz2_farm/ --csv summary.csv
"""

import argparse
import csv
import glob
import os
from collections import Counter
from typing import Dict, List, NamedTuple, Optional, Tuple


class CaseResult(NamedTuple):
    case_id: str
    yaml_file: str
    status: Optional[str]
    reason: str
    log_path: Optional[str]


def _read_table(table_path: str) -> Dict[str, str]:
    """Parse table.dat into {case_id: yaml_file}."""
    cases = {}
    with open(table_path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            case_id, _, rest = line.partition(" ")
            cases[case_id] = rest
    return cases


def _read_statuses(statuses_dir: str) -> Dict[str, Tuple[str, str]]:
    """Parse all STATUSES/status.* files into {case_id: (status, reason)}.

    A case can appear in more than one status file (e.g. after a resubmit);
    the most recently modified file wins.
    """
    results: Dict[str, Tuple[str, str]] = {}
    if not os.path.isdir(statuses_dir):
        return results

    status_files = sorted(
        glob.glob(os.path.join(statuses_dir, "status.*")),
        key=os.path.getmtime,
    )
    for path in status_files:
        with open(path) as f:
            for line in f:
                parts = line.split()
                if len(parts) < 2:
                    continue
                case_id, status = parts[0], parts[1]
                if len(parts) >= 3:
                    reason = parts[2]
                else:
                    # Older-format line (no reason field, e.g. meta-farm's own template)
                    reason = "OK" if status == "0" else "UNKNOWN"
                results[case_id] = (status, reason)
    return results


def summarize(farm_dir: str, working_dir_prefix: str = "RUN") -> List[CaseResult]:
    table_path = os.path.join(farm_dir, "table.dat")
    statuses_dir = os.path.join(farm_dir, "STATUSES")

    cases = _read_table(table_path)
    statuses = _read_statuses(statuses_dir)

    results = []
    for case_id, yaml_file in cases.items():
        case_dir = os.path.join(farm_dir, f"{working_dir_prefix}{case_id}")
        log_path = os.path.join(case_dir, "case.log")
        log_path = log_path if os.path.isfile(log_path) else None

        if case_id not in statuses:
            # No STATUSES entry: either never scheduled, or killed mid-run
            # (e.g. a meta-job hitting its walltime) before it could write one.
            reason = "TIMEOUT_OR_KILLED" if log_path else "NOT_RUN"
            results.append(CaseResult(case_id, yaml_file, None, reason, log_path))
            continue

        status, reason = statuses[case_id]
        results.append(CaseResult(case_id, yaml_file, status, reason, log_path))

    return results


def write_csv(results: List[CaseResult], output_path: str) -> None:
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", "yaml_file", "status", "reason", "log_path"])
        for r in results:
            writer.writerow([
                r.case_id,
                r.yaml_file,
                r.status if r.status is not None else "",
                r.reason,
                r.log_path or "",
            ])


def print_summary(results: List[CaseResult]) -> None:
    reason_counts = Counter(r.reason for r in results)
    total = len(results)
    n_success = reason_counts.get("OK", 0)
    n_not_run = reason_counts.get("NOT_RUN", 0) + reason_counts.get("TIMEOUT_OR_KILLED", 0)
    n_failed = total - n_success - n_not_run

    print(f"Total cases:   {total}")
    print(f"  Succeeded:   {n_success}")
    print(f"  Failed:      {n_failed}")
    print(f"  Not run yet: {n_not_run}")

    if n_failed or n_not_run:
        print("\nBreakdown:")
        for reason, count in sorted(reason_counts.items()):
            if reason == "OK":
                continue
            print(f"  {reason:20s} {count}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("farm_dir", help="Path to the meta-farm directory (containing table.dat and STATUSES/)")
    parser.add_argument("--working-dir-prefix", default="RUN", help="Per-case working directory prefix (default: RUN)")
    parser.add_argument("--csv", default=None, help="Optional path to write a full per-case CSV summary")
    parser.add_argument("--list", action="store_true", help="Print one line per case")
    parser.add_argument("--failed-only", action="store_true", help="With --list, show only failed/not-run cases")
    args = parser.parse_args()

    table_path = os.path.join(args.farm_dir, "table.dat")
    if not os.path.isfile(table_path):
        parser.error(f"table.dat not found in {args.farm_dir}")

    results = summarize(args.farm_dir, args.working_dir_prefix)

    print_summary(results)

    if args.list:
        to_show = [r for r in results if r.reason != "OK"] if args.failed_only else results
        print()
        for r in to_show:
            print(f"{r.case_id}\t{r.status if r.status is not None else '-'}\t{r.reason}\t{r.yaml_file}")

    if args.csv:
        write_csv(results, args.csv)
        print(f"\nCSV summary written to: {args.csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
