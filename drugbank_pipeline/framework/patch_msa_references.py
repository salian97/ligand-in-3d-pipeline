"""
Patch every YAML case in a run directory to reference its protein's
precomputed MSA (see precompute_msas.py), so boltz predict no longer needs
--use_msa_server (and can therefore run on compute nodes with no internet).

For each subdir_code -> uniprot_id mapping in subdirectory_key.csv, inserts
    msa: <msa_dir>/<uniprot_id>.csv
right after the "sequence:" line of the protein block in every YAML file in
that subdirectory.

Safety properties:
- Idempotent: a file already patched is left untouched, so this is safe to
  re-run (e.g. to pick up proteins whose MSA finished later).
- Block-aware: only patches a "sequence:" line that sits inside a "protein:"
  list item, not e.g. an "rna:"/"dna:" entry, which also has a "sequence:"
  field but no per-protein MSA.
- Ambiguity-safe: a file with more than one protein entry (a multi-chain
  complex of different proteins) is skipped rather than guessed at, since
  subdirectory_key.csv only records one uniprot_id per subdirectory.
- Sequence-verified by default: before patching, the file's own protein
  sequence is compared against the representative sequence recorded for
  that subdirectory's protein (the same one precompute_msas.py used). A
  mismatch is skipped and logged rather than silently attaching the wrong
  MSA. Use --skip-sequence-check to skip this (faster, less safe).
- Atomic writes: each file is written to a temporary path and moved into
  place with os.replace, so a crash or a full disk mid-write cannot leave a
  half-written YAML behind.
- Never crashes on one bad file: every per-file problem is caught, logged
  to <run_dir>/msa_patch_failures.log, and counted, and the run continues.

Usage:
    python -m drugbank_pipeline.framework.patch_msa_references /path/to/run_dir
    python -m drugbank_pipeline.framework.patch_msa_references /path/to/run_dir --dry-run
"""

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Statuses that mean "nothing to worry about" - not written to the failure log.
_BENIGN_STATUSES = {"patched", "already_patched", "would_patch", "missing_msa"}


def load_subdir_to_protein(subdirectory_key_csv: Path) -> Dict[str, str]:
    mapping = {}
    with open(subdirectory_key_csv) as f:
        for row in csv.DictReader(f):
            mapping[row["subdir_code"]] = row["uniprot_id"]
    return mapping


def _yaml_files(subdir: Path) -> List[Path]:
    return sorted(subdir.glob("*.yaml")) + sorted(subdir.glob("*.yml"))


def get_representative_sequence(yaml_dir: Path, subdir_code: str) -> Optional[str]:
    """Same lookup precompute_msas.py used to pick the sequence for this protein's MSA."""
    import yaml as pyyaml

    for yaml_file in _yaml_files(yaml_dir / subdir_code):
        try:
            data = pyyaml.safe_load(yaml_file.read_text())
            for entry in data.get("sequences", []):
                if "protein" in entry:
                    return entry["protein"]["sequence"]
        except Exception:  # noqa: BLE001 - try the next file
            continue
    return None


def _extract_sequence_value(line: str) -> str:
    return line.split(":", 1)[1].strip().strip('"').strip("'")


def _plan_patch(lines: List[str], expected_sequence: Optional[str]) -> Tuple[str, Optional[int], Optional[str]]:
    """Decide what should happen to this file. Returns (status, insert_at_index, indent)."""
    # Use enumerate directly instead of _iter_protein_sequence_lines' lines.index
    # (which is O(n) per call and ambiguous with duplicate lines).
    protein_seq_lines = []
    in_protein_block = False
    block_indent = -1
    for i, line in enumerate(lines):
        stripped = line.strip()
        indent_len = len(line) - len(line.lstrip())
        if stripped.startswith("- protein:"):
            in_protein_block = True
            block_indent = indent_len
        elif stripped.startswith("- ") and in_protein_block and indent_len <= block_indent:
            in_protein_block = False
        if in_protein_block and stripped.startswith("sequence:"):
            protein_seq_lines.append((i, line[:indent_len]))

    if not protein_seq_lines:
        return "no_protein_block_found", None, None
    if len(protein_seq_lines) > 1:
        return "multiple_protein_blocks_skipped", None, None

    idx, indent = protein_seq_lines[0]
    value = _extract_sequence_value(lines[idx])

    if expected_sequence is not None and value != expected_sequence:
        return "sequence_mismatch", None, None

    if idx + 1 < len(lines) and lines[idx + 1].strip().startswith("msa:"):
        return "already_patched", None, None

    return "would_patch", idx, indent


def patch_yaml_file(yaml_path: Path, msa_path: Path, expected_sequence: Optional[str], dry_run: bool) -> str:
    lines = yaml_path.read_text().splitlines(keepends=True)
    status, idx, indent = _plan_patch(lines, expected_sequence)

    if status != "would_patch" or dry_run:
        return status

    lines.insert(idx + 1, f"{indent}msa: {msa_path}\n")
    tmp_path = yaml_path.with_suffix(yaml_path.suffix + ".tmp")
    tmp_path.write_text("".join(lines))
    os.replace(tmp_path, yaml_path)  # atomic on POSIX: no half-written file possible
    return "patched"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="Run directory containing yamls/ and subdirectory_key.csv")
    parser.add_argument("--msa-dir", default=None, help="Directory of <uniprot_id>.csv MSA files (default: <run_dir>/msa_cache)")
    parser.add_argument("--dry-run", action="store_true", help="Report what would be patched without writing anything")
    parser.add_argument(
        "--skip-sequence-check",
        action="store_true",
        help="Skip verifying each file's sequence matches the protein's representative sequence (faster, less safe)",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    yaml_dir = run_dir / "yamls"
    key_csv = run_dir / "subdirectory_key.csv"
    msa_dir = Path(args.msa_dir) if args.msa_dir else run_dir / "msa_cache"
    fail_log = run_dir / "msa_patch_failures.log"

    subdir_to_protein = load_subdir_to_protein(key_csv)
    counts: Dict[str, int] = {}
    problem_files = []

    with open(fail_log, "a") as logf:
        for subdir_code, uniprot_id in subdir_to_protein.items():
            subdir = yaml_dir / subdir_code
            if not subdir.is_dir():
                continue

            msa_path = msa_dir / f"{uniprot_id}.csv"
            if not msa_path.exists():
                n = len(_yaml_files(subdir))
                counts["missing_msa"] = counts.get("missing_msa", 0) + n
                continue

            expected_seq = None
            if not args.skip_sequence_check:
                expected_seq = get_representative_sequence(yaml_dir, subdir_code)

            for yaml_file in _yaml_files(subdir):
                try:
                    status = patch_yaml_file(yaml_file, msa_path, expected_seq, args.dry_run)
                except Exception as e:  # noqa: BLE001 - never let one bad file kill the run
                    status = f"ERROR: {type(e).__name__}: {e}"

                counts[status] = counts.get(status, 0) + 1
                if status not in _BENIGN_STATUSES:
                    logf.write(f"{yaml_file}\t{status}\n")
                    logf.flush()
                    problem_files.append((yaml_file, status))

    print("Patch results:", counts)
    if problem_files:
        print(f"\n{len(problem_files)} files need attention (see {fail_log}):")
        for f, s in problem_files[:10]:
            print(f"  {f}: {s}")
        if len(problem_files) > 10:
            print("  ...")

    return 1 if problem_files else 0


if __name__ == "__main__":
    sys.exit(main())
