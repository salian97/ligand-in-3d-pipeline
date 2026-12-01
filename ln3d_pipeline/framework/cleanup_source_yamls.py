"""
Delete a case's *source* YAML input, once it is comprehensively re-confirmed
that both a structure and an affinity prediction were genuinely produced for
it - not the same risk class as cleanup_batch_cache.py, which only ever
touches regenerable cache. A deleted YAML cannot be regenerated from the out_dir
(the framework's YAML generator, not this file, is its only other source), so
this module re-verifies from scratch rather than trusting a CSV row at face
value: a corrupt write, a stale duplicate row, or a moved/truncated .cif
should all result in "leave it alone", never "delete it anyway".

For every case, independently of whatever originally gated writing its
RESULTS/results.*.csv row:
  - the row's cif_path must still exist, be non-empty, and start with "data_"
    (the standard first line of an mmCIF file) - a cheap but real sanity
    check that this is a genuine structure file, not an empty or truncated one
  - affinity_pred_value AND affinity_probability_binary must both be present
    and non-blank in the row (affinity is a second, separate boltz pass -
    see consolidate_case_result.py - so this confirms it actually ran), but
    ONLY for a case that asked for affinity in the first place. The source
    YAML is the authority on that: yaml_builder writes a `properties:` block
    only where Boltz accepts an affinity binder, which is a single
    small-molecule ligand chain. A protein, antibody, DNA or RNA ligand
    completes with no affinity at all, and demanding one used to mean their
    source YAMLs were never cleaned up.
Only if every check passes is <yaml_root>/<subdir>/<case>.yaml removed, where
<subdir> is parsed from the row's own cif_path
(.../boltz_results_<subdir>/predictions/<case>/...), not guessed.

Reads every RESULTS/results*.csv itself (not combine_results.py's output) and
dedupes in memory, preferring a row with real affinity data over one
without, exactly like combine_results.py - so this doesn't depend on that
script having been run first, and reflects the current on-disk state.

Usage:
    python -m ln3d_pipeline.framework.cleanup_source_yamls \\
        --results-dir /path/to/farm/RESULTS --yaml-dir /path/to/farm/yamls
    python -m ln3d_pipeline.framework.cleanup_source_yamls ... --execute
"""

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Optional

import yaml

_BATCH_SUBDIR_RE = re.compile(r"boltz_results_([^/]+)/predictions/")


def _is_better(candidate: dict, current: dict) -> bool:
    candidate_has_affinity = candidate.get("affinity_pred_value", "") not in ("", None)
    current_has_affinity = current.get("affinity_pred_value", "") not in ("", None)
    if candidate_has_affinity != current_has_affinity:
        return candidate_has_affinity
    return True


def _best_row_per_case(results_dir: Path) -> dict:
    best: dict = {}
    for csv_path in sorted(Path(results_dir).glob("results*.csv")):
        try:
            with csv_path.open(newline="") as f:
                for row in csv.DictReader(f):
                    case = row.get("case")
                    if not case:
                        continue
                    if case not in best or _is_better(row, best[case]):
                        best[case] = row
        except OSError:
            continue  # a CSV mid-write elsewhere; just skip it this pass
    return best


def _yaml_requests_affinity(yaml_path: Path) -> Optional[bool]:
    """Whether this case ever asked for an affinity prediction.

    None means the YAML could not be read, which callers must treat as "do
    not delete" rather than as "no affinity expected" -- this module's whole
    posture is that an unanswerable question is a refusal.
    """
    try:
        data = yaml.safe_load(yaml_path.read_text())
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(data, dict):
        return None
    return bool(data.get("properties"))


def verify_case_complete_for_deletion(
    cif_path: Path, row: dict, yaml_path: Optional[Path] = None
) -> tuple:
    """Independently re-confirms a case is genuinely done. Returns (ok, reason).

    Deliberately re-checks the filesystem rather than trusting the CSV alone:
    this runs immediately before destroying the one input that could
    regenerate this case, so it is intentionally more paranoid than the
    check that originally gated writing the row (see consolidate_one).
    """
    if not cif_path.is_file():
        return False, "cif_path no longer exists"
    try:
        size = cif_path.stat().st_size
    except OSError as e:
        return False, f"cannot stat cif: {e}"
    if size == 0:
        return False, "cif file is empty"
    try:
        with cif_path.open("rb") as f:
            head = f.read(16)
    except OSError as e:
        return False, f"cannot read cif: {e}"
    if not head.lstrip().startswith(b"data_"):
        return False, "cif does not start with 'data_' - does not look like a real mmCIF file"
    # Affinity is required only of a case that requested it. Without the
    # source YAML we cannot tell, so we keep the old, stricter rule: refusing
    # to delete is always the safe error here.
    wants_affinity = True
    if yaml_path is not None:
        requested = _yaml_requests_affinity(Path(yaml_path))
        if requested is None:
            return False, "cannot read source yaml to tell whether affinity was requested"
        wants_affinity = requested

    if wants_affinity:
        if row.get("affinity_pred_value", "") in ("", None):
            return False, "affinity_pred_value missing/blank"
        if row.get("affinity_probability_binary", "") in ("", None):
            return False, "affinity_probability_binary missing/blank"
    return True, "ok"


def sweep_source_yamls(results_dir, yaml_root, dry_run: bool = True) -> dict:
    """Delete (or, if dry_run, report) the source YAML for every case that
    re-verification confirms is genuinely, fully done."""
    stats = {"deleted": 0, "already_gone": 0, "failed_verification": 0, "unparseable_path": 0, "bytes_freed": 0}
    yaml_root = Path(yaml_root)
    best = _best_row_per_case(Path(results_dir))

    for case, row in best.items():
        cif_path = Path(row.get("cif_path", ""))

        # The YAML is resolved before verification, not after, because
        # verification now consults it to decide whether affinity was ever
        # expected for this case.
        m = _BATCH_SUBDIR_RE.search(str(cif_path))
        if not m:
            stats["unparseable_path"] += 1
            sys.stderr.write(f"cleanup_source_yamls: skipping {case}: could not parse batch subdir from {cif_path}\n")
            continue
        subdir = m.group(1)

        yaml_path = yaml_root / subdir / f"{case}.yaml"
        if not yaml_path.is_file():
            stats["already_gone"] += 1
            continue

        ok, reason = verify_case_complete_for_deletion(cif_path, row, yaml_path)
        if not ok:
            stats["failed_verification"] += 1
            sys.stderr.write(f"cleanup_source_yamls: skipping {case}: {reason}\n")
            continue

        try:
            size = yaml_path.stat().st_size
        except OSError:
            size = 0
        if not dry_run:
            yaml_path.unlink()
        stats["deleted"] += 1
        stats["bytes_freed"] += size

    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", required=True, type=Path, help="Farm's RESULTS/ directory")
    parser.add_argument("--yaml-dir", required=True, type=Path, help="Root of the farm's yamls/ tree (contains <subdir>/<case>.yaml)")
    parser.add_argument("--execute", action="store_true", help="Actually delete; without this, only reports what would happen")
    args = parser.parse_args()

    if not args.results_dir.is_dir():
        parser.error(f"--results-dir does not exist: {args.results_dir}")
    if not args.yaml_dir.is_dir():
        parser.error(f"--yaml-dir does not exist: {args.yaml_dir}")

    dry_run = not args.execute
    verb = "Scanning (dry run)" if dry_run else "Deleting"
    print(f"{verb} source YAMLs for fully-confirmed cases under {args.yaml_dir}\n")

    stats = sweep_source_yamls(args.results_dir, args.yaml_dir, dry_run=dry_run)

    print(
        f"{'Would delete' if dry_run else 'Deleted'} {stats['deleted']} source YAML file(s) "
        f"({stats['bytes_freed'] / 1e6:.1f} MB)\n"
        f"Already gone: {stats['already_gone']}\n"
        f"Failed re-verification (left in place): {stats['failed_verification']}\n"
        f"Unparseable cif_path (left in place): {stats['unparseable_path']}"
    )
    if dry_run:
        print("\nThis was a dry run - nothing was deleted. Pass --execute to apply.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
