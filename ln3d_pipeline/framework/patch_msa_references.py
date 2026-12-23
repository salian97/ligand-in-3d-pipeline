"""
Patch every YAML case in a run directory so each of its protein chains
references that chain's precomputed MSA (see precompute_msas.py), so
`boltz predict` no longer needs --use_msa_server.

Every protein chain in a case gets its own `msa:` line, inserted after that
chain's `sequence:`. A case may have more than one -- a protein-protein
complex has an MSA for its target and another for its protein ligand -- and
Boltz auto-generates an MSA for any protein chain that lacks one, so missing
a chain means silently needing the MSA server after all.

The MSA for a chain is found from the chain's own sequence
(msa_handler.msa_key), not from a per-subdirectory target id. That is what
makes several chains per file possible, and it removes a whole class of
mistake: the MSA is derived from the sequence it will sit next to, so
attaching the wrong one is not expressible.

Safety properties:
- Idempotent: a chain already carrying an `msa:` is left alone, so this is
  safe to re-run (e.g. to pick up sequences whose MSA finished later).
- Block-aware: only a `sequence:` inside a `protein:` list item is patched,
  never an `rna:`/`dna:` entry, which also has a `sequence:` field but takes
  no MSA.
- All-or-nothing per file: a case is patched only when every one of its
  protein chains has an MSA on disk. Patching some and not others would
  leave a file that looks done but still needs the MSA server.
- Atomic writes: each file is written to a temporary path and moved into
  place with os.replace, so a crash or a full disk mid-write cannot leave a
  half-written YAML behind.
- Never crashes on one bad file: every per-file problem is caught, logged
  to <run_dir>/msa_patch_failures.log, and counted, and the run continues.

Usage:
    python -m ln3d_pipeline.framework.patch_msa_references /path/to/run_dir
    python -m ln3d_pipeline.framework.patch_msa_references /path/to/run_dir --dry-run
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .msa_handler import MSA_SUFFIXES, msa_key, precomputed_msa_path

# Statuses that mean "nothing to worry about" - not written to the failure log.
_BENIGN_STATUSES = {"patched", "already_patched", "would_patch", "missing_msa"}


def find_msa(msa_dir: Path, sequence: str) -> Optional[Path]:
    """This sequence's alignment in the cache, whichever format wrote it.

    Goes through `precomputed_msa_path`, the single lookup every other
    consumer already used. This module did not, and built its path as
    `<msa_key>.csv` by hand -- so when the local MMseqs2 search began
    writing `.a3m`, every case here reported `missing_msa`. That status is
    treated as benign, so the stage exited 0 and the entire run folded with
    no alignment at all, with every stage reporting green.
    """
    candidate = Path(precomputed_msa_path(str(msa_dir), sequence))
    return candidate if candidate.is_file() else None


def _yaml_files(root: Path) -> List[Path]:
    return sorted(root.rglob("*.yaml")) + sorted(root.rglob("*.yml"))


def _sequence_value(line: str) -> str:
    return line.split(":", 1)[1].strip().strip('"').strip("'")


def protein_sequence_lines(lines: List[str]) -> List[Tuple[int, str, str]]:
    """Every protein chain's `sequence:` line, as (index, indent, sequence).

    Walks the file as text rather than parsing and re-dumping it, so a case
    that is already correct is left byte-identical and nothing else in the
    file can be reformatted by accident.
    """
    found: List[Tuple[int, str, str]] = []
    in_protein_block = False
    block_indent = -1

    for i, line in enumerate(lines):
        stripped = line.strip()
        indent_len = len(line) - len(line.lstrip())

        if stripped.startswith("- protein:"):
            in_protein_block = True
            block_indent = indent_len
        elif stripped.startswith("- ") and in_protein_block and indent_len <= block_indent:
            # A new list item at or outside the protein item's indent ends it.
            in_protein_block = False

        if in_protein_block and stripped.startswith("sequence:"):
            found.append((i, line[:indent_len], _sequence_value(line)))

    return found


def _already_patched(lines: List[str], index: int) -> bool:
    return index + 1 < len(lines) and lines[index + 1].strip().startswith("msa:")


def patch_yaml_file(yaml_path: Path, msa_dir: Path, dry_run: bool) -> str:
    lines = yaml_path.read_text().splitlines(keepends=True)
    chains = protein_sequence_lines(lines)

    if not chains:
        # A case with no protein at all is legitimate; it simply needs no MSA.
        return "no_protein_block_found"

    pending = []
    for index, indent, sequence in chains:
        if _already_patched(lines, index):
            continue
        msa_path = find_msa(msa_dir, sequence)
        if msa_path is None:
            # Patching the other chains would produce a file that looks done
            # but still auto-generates an MSA for this one.
            return "missing_msa"
        pending.append((index, indent, msa_path))

    if not pending:
        return "already_patched"
    if dry_run:
        return "would_patch"

    # Bottom-up, so each insertion leaves the earlier indices valid.
    for index, indent, msa_path in sorted(pending, reverse=True):
        lines.insert(index + 1, f"{indent}msa: {msa_path}\n")

    tmp_path = yaml_path.with_suffix(yaml_path.suffix + ".tmp")
    tmp_path.write_text("".join(lines))
    os.replace(tmp_path, yaml_path)  # atomic on POSIX: no half-written file possible
    return "patched"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="Run directory containing yamls/")
    parser.add_argument("--msa-dir", default=None, help="Directory of <msa_key>.{csv,a3m} MSA files (default: <run_dir>/msa_cache)")
    parser.add_argument("--dry-run", action="store_true", help="Report what would be patched without writing anything")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    yaml_dir = run_dir / "yamls"
    msa_dir = Path(args.msa_dir) if args.msa_dir else run_dir / "msa_cache"
    fail_log = run_dir / "msa_patch_failures.log"

    counts: Dict[str, int] = {}
    problem_files = []

    with open(fail_log, "a") as logf:
        for yaml_file in _yaml_files(yaml_dir):
            try:
                status = patch_yaml_file(yaml_file, msa_dir, args.dry_run)
            except Exception as e:  # noqa: BLE001 - never let one bad file kill the run
                status = f"ERROR: {type(e).__name__}: {e}"

            counts[status] = counts.get(status, 0) + 1
            if status not in _BENIGN_STATUSES:
                logf.write(f"{yaml_file}\t{status}\n")
                logf.flush()
                problem_files.append((yaml_file, status))

    print("Patch results:", counts)
    if counts.get("missing_msa"):
        print(
            f"{counts['missing_msa']} cases are waiting on an MSA that is not in "
            f"{msa_dir} yet; re-run precompute_msas.py, then this, to pick them up."
        )

    # A few cases waiting on an alignment is ordinary: those sequences failed
    # and Stage B excludes them. *Every* case waiting, with none patched, is
    # not -- it means the cache and this patcher disagree about what is in
    # there, and carrying on would fold the entire run with no alignment while
    # every stage reported success. Fail loudly instead: the callers run under
    # `set -e`, so this stops the submission before any GPU time is spent.
    patched_any = sum(
        counts.get(status, 0)
        for status in ("patched", "already_patched", "would_patch")
    )
    if counts.get("missing_msa") and not patched_any:
        cached = sorted({p.suffix.lstrip(".") for p in Path(msa_dir).glob("*.*")})
        print(
            f"\nERROR: not one case could be patched, yet {counts['missing_msa']} "
            f"need an alignment.\n"
            f"  Cache:     {msa_dir}\n"
            f"  Holds:     {', '.join(cached) if cached else '(nothing)'}\n"
            f"  Looked for: {', '.join(s.lstrip('.') for s in MSA_SUFFIXES)}\n"
            "This is a systemic mismatch, not a few failed sequences. Folding "
            "now would silently produce a whole run with no alignments.",
            file=sys.stderr,
        )
        return 2

    if problem_files:
        print(f"\n{len(problem_files)} files need attention (see {fail_log}):")
        for f, s in problem_files[:10]:
            print(f"  {f}: {s}")
        if len(problem_files) > 10:
            print("  ...")

    return 1 if problem_files else 0


if __name__ == "__main__":
    sys.exit(main())
