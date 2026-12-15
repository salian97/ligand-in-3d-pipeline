"""
Report which parts of Ln3DP are usable on this machine, and how to fix the rest.

This is what replaces "bundled" in the paper's sense. Ln3DP does not copy
other people's software into itself: external tools install as optional
dependencies under their own licences, and two of them cannot be installed
automatically at all -- CNS is obtained by the user, and AlphaFold3's weights
need approval from Google DeepMind and may not be redistributed. The honest
substitute for bundling is a command that says, precisely, what is here, what
is not, and what to run.

    ln3dp-doctor
    python -m ln3d_pipeline.doctor        # equivalent, no install needed

Exits 0 whether or not anything is missing, because a report that fails is
annoying to run. Pass --strict to exit 1 when something required is absent,
which is what a job script wants.
"""

import argparse
import sys
from typing import List, Tuple

from ln3d_pipeline import msa
from ln3d_pipeline.connectors import all_connectors, distribution_version

#: Packages the pipeline needs for any run at all. Mirrors the `dependencies`
#: list in pyproject.toml plus RDKit; tests/test_connectors.py asserts the two
#: stay in step, because a list duplicated by hand drifts by hand.
CORE = [
    ("pandas", "Input parsing and the canonical table"),
    ("pyyaml", "Reading and writing Boltz-2 YAML"),
    ("numpy", "Confidence and affinity arrays"),
    ("requests", "MSA precompute against the ColabFold server"),
    ("openpyxl", "Excel input"),
    ("rdkit", "Conformer generation, SMILES and InChI validation"),
]

#: Optional features and the extra that installs each. Mirrors
#: pyproject.toml's [project.optional-dependencies]; same test guards it.
FEATURES: List[Tuple[str, Tuple[str, ...], str]] = [
    ("mysql", ("SQLAlchemy", "PyMySQL"), "Read a ligand/target database directly out of SQL"),
]


def _render(rows) -> List[str]:
    """Align on the widest value actually present, so a long version string
    (the Alliance wheelhouse appends '+computecanada' to everything) does not
    push the description out of its column."""
    if not rows:
        return []
    name_width = max(len(str(row[0])) for row in rows)
    status_width = max(len(str(row[2])) for row in rows)
    lines = []
    for name, detail, status, ok in rows:
        mark = "ok " if ok else "-- "
        lines.append(
            f"  {mark} {name:<{name_width}}  {status:<{status_width}}  {detail}"
        )
    return lines


def report() -> Tuple[List[str], bool]:
    """Build the report. Returns (lines, everything_required_present)."""
    lines: List[str] = ["Ln3DP environment check", ""]
    complete = True

    lines.append("Core -- needed for any run")
    core_rows = []
    for distribution, detail in CORE:
        found = distribution_version(distribution)
        if found is None:
            complete = False
        core_rows.append((distribution, detail, found or "MISSING", found is not None))
    lines += _render(core_rows)
    lines.append("")

    lines.append("Connectors -- external tools, installed separately")
    connector_rows = []
    remedies = []
    for connector in all_connectors():
        state = connector.availability()
        detail = connector.role
        if connector.paper_section:
            detail = f"{detail}  (paper {connector.paper_section})"
        if connector.environment.value != "in_process":
            detail = f"[{connector.environment.value}] {detail}"
        connector_rows.append((state.name, detail, state.status, state.installed))
        if not state.installed and state.remedy:
            remedies.append((state.name, state.remedy))
    if connector_rows:
        lines += _render(connector_rows)
    else:
        lines.append("  (none registered)")
    lines.append("")

    lines.append("Where alignments come from")
    msa_rows = []
    for state in msa.availability_report():
        msa_rows.append((state.name, state.detail, state.status, state.installed))
        if not state.installed and state.remedy:
            remedies.append((state.name, state.remedy))
    # A provider missing is normal -- the local search needs 578 GB of
    # databases and almost no deployment has them, which is exactly why
    # ColabFold is the default. What is *not* normal is the configured
    # provider being unusable, because that stops a run rather than
    # degrading it, so only that marks the report incomplete.
    trailing: List[str] = []
    try:
        selected = msa.resolve_provider()
    except msa.MsaError as exc:
        complete = False
        first, *rest = str(exc).splitlines()
        msa_rows.append(("selected", first, "FAILED", False))
        trailing = [f"      {line.strip()}" for line in rest if line.strip()]
    else:
        msa_rows.append((
            "selected",
            f"writes .{selected.output_format}; "
            + ("pairs chains of a complex"
               if selected.pairs_chains
               else "cannot pair chains of a complex (a3m carries no taxonomy)")
            + "; runs "
            + ("as its own Slurm job, which Stage B waits for"
               if selected.needs_compute_node else "inline on the login node"),
            selected.name,
            True,
        ))
    lines += _render(msa_rows) + trailing
    lines.append("")

    lines.append("Optional features")
    feature_rows = []
    for extra, distributions, detail in FEATURES:
        versions = {d: distribution_version(d) for d in distributions}
        present = all(v is not None for v in versions.values())
        status = ", ".join(
            f"{d} {v}" if v else f"{d} MISSING" for d, v in versions.items()
        )
        feature_rows.append((extra, detail, "ok" if present else "MISSING", present))
        if not present:
            remedies.append((extra, f"pip install 'ln3d-pipeline[{extra}]'"))
    lines += _render(feature_rows)

    if remedies:
        lines += ["", "To install what is missing:"]
        for name, remedy in remedies:
            first, *rest = remedy.splitlines()
            lines.append(f"  {name}:")
            lines.append(f"    {first}")
            lines += [f"    {line.strip()}" for line in rest]

    lines += [
        "",
        "Nothing here is bundled with Ln3DP: each tool is installed under its own",
        "licence. CNS (for HADDOCK3) and AlphaFold3's weights cannot be installed",
        "automatically at all -- see README.md, 'Scope'.",
    ]
    return lines, complete


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument(
        "--strict", action="store_true",
        help="Exit 1 if anything required is missing (for use in job scripts)",
    )
    args = parser.parse_args()

    lines, complete = report()
    print("\n".join(lines))
    return 0 if complete or not args.strict else 1


if __name__ == "__main__":
    sys.exit(main())
