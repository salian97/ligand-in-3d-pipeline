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
which is what a job script wants. The one exception is a config file this
cannot read: then nothing could be checked at all, so it exits 1 either way
and says what is wrong with the file.

It also reports **every setting and where its value came from**, and says
loudly which ones are still the committed defaults. That last part is the
point: a value nobody chose is this project's least favourite kind of
failure, and the config layer's one real trap is a sparse `$LN3DP_CONFIG`
file silently reverting the rest to values sized for somebody else's run.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from ln3d_pipeline.config.sources import ConfigError, Source

#: Placeholders whose committed value might, by luck, still be right --
#: checked by seeing whether what it names exists. `~/envs/drugbank-in-3d`
#: is a plausible place to have put a virtualenv, in a way that
#: `your-slurm-account` is not a plausible account, so this one is reported
#: as unset only when the directory is not there either.
EXISTS_IF_SET = {"VENV_PATH"}

#: Placeholders only a scheduler reads. With an executor that has none --
#: `local` or `parallel` on a workstation -- nothing is charged to an account
#: and nobody is mailed, so reporting these as NEVER SET would make
#: `--strict` fail on every laptop for values that machine has no use for.
SCHEDULER_ONLY = {"SLURM_ACCOUNT", "MAIL_USER"}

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

#: RDKit is the one core package that is not a pip install everywhere. On
#: an Alliance cluster the wheelhouse ships a deliberate dummy wheel that
#: refuses to install and tells you to load the module instead, and the
#: module has to be loaded *before* the virtualenv is created, because
#: that is when its presence is baked in. Everywhere else it is ordinary.
RDKIT_REMEDY_MODULE = (
    "module load rdkit/2024.09.6\n"
    "The wheelhouse's rdkit wheel is a deliberate dummy that refuses to\n"
    "install: RDKit comes from the module. Load it BEFORE creating the\n"
    "virtualenv -- its presence is baked in at creation time."
)
RDKIT_REMEDY_PIP = "pip install 'ln3d-pipeline[rdkit]'"


def has_module_system() -> bool:
    """`connectors.base.has_module_system`, imported when called: importing
    the connectors package reads the settings, and this module must not do
    that at import or an unreadable config file becomes a traceback instead
    of the report that says what is wrong with it."""
    from ln3d_pipeline.connectors.base import has_module_system as probe
    return probe()


def core_remedies(missing: List[str]) -> List[Tuple[str, str]]:
    """How to install the packages without which nothing runs.

    These had none until now: the Core loop marked a package MISSING and
    never added an instruction, so the one category that stops *every* run
    was the one category with no way out of it.

    The five declared dependencies share a single remedy, because they
    come from one install and listing `pip install pandas` five times is
    noise. RDKit gets its own, because it is the one that differs by site.
    """
    remedies = []
    declared = [name for name in missing if name != "rdkit"]
    if declared:
        install = ("pip install --no-index -r requirements.txt"
                   if has_module_system() else "pip install -e .")
        remedies.append((
            ", ".join(declared),
            f"{install}\nAll of these are declared dependencies, so one "
            f"install covers them."))
    if "rdkit" in missing:
        remedies.append((
            "rdkit",
            RDKIT_REMEDY_MODULE if has_module_system() else RDKIT_REMEDY_PIP))
    return remedies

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


def _display(value) -> str:
    """One setting's value, as a person reads it."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return " ".join(str(v) for v in value) or "(none)"
    text = str(value)
    return text if text else "(empty)"


def _never_set(resolved) -> bool:
    """A placeholder still in use, and not accidentally correct."""
    if not resolved.unset:
        return False
    if resolved.name in EXISTS_IF_SET:
        return not Path(str(resolved.value)).expanduser().is_dir()
    return True


#: Widest the value column is allowed to make every *other* row. A handful
#: of values are long paths -- the CVMFS database directories are 78
#: characters -- and aligning on those would push every note out past
#: column 100. Past the cap a value simply overflows and carries its own
#: note right, which costs one row's tidiness instead of the whole table's.
VALUE_COLUMN_CAP = 26


def _settings_rows(rows) -> List[str]:
    """Three columns: name, value, and a note. Aligned on what is there."""
    if not rows:
        return []
    name_width = max(len(r[1]) for r in rows)
    value_width = min(max(len(r[2]) for r in rows), VALUE_COLUMN_CAP)
    return [
        f"  {mark} {name:<{name_width}}  {value:<{value_width}}  {note}".rstrip()
        for mark, name, value, note in rows
    ]


def _selected_executor():
    """The executor a run here would use, or None if none is usable."""
    from ln3d_pipeline import executors

    try:
        return executors.resolve()
    except executors.ExecutorError:
        return None


def settings_report(needs_scheduler: Optional[bool] = None) -> Tuple[List[str], List[str], bool]:
    """Every setting, grouped by where its value came from.

    Returns (lines, names_never_set, ok). Grouped rather than listed with a
    provenance column, so that the committed defaults form one block with a
    heading that can say what they are -- which is the part a person is
    least likely to have thought about and most likely to be bitten by.

    `needs_scheduler` False moves the Slurm-only placeholders out of NEVER
    SET; None asks which executor a run would use. When that cannot be
    told, they are treated as needed -- the conservative reading.
    """
    # Imported here, not at module scope: this import is what reads the
    # config files, and a file that cannot be read must produce a report
    # saying so rather than a traceback from somebody's import statement.
    from ln3d_pipeline.config import sources
    from ln3d_pipeline.config import cluster_settings  # noqa: F401  (registers)

    lines = ["Settings -- where each value comes from"]
    files = sources.files_in_use()
    if files:
        for path in files:
            lines.append(f"  reading  {path}")
    else:
        lines.append("  reading  no config file -- run `ln3dp init` to write one")
    lines.append("")

    if needs_scheduler is None:
        selected = _selected_executor()
        needs_scheduler = selected is None or selected.has_scheduler

    chosen, never_set, defaults, unneeded = [], [], [], []
    for resolved in sources.registry():
        value = _display(resolved.value)
        if resolved.source is not Source.DEFAULT:
            chosen.append(("ok ", resolved.name, value, resolved.origin_brief))
        elif _never_set(resolved) and not needs_scheduler and resolved.name in SCHEDULER_ONLY:
            unneeded.append(("-- ", resolved.name, value,
                             "read only by Slurm; this executor has no scheduler"))
        elif _never_set(resolved):
            missing = f"nothing sets {resolved.key} or {resolved.env}"
            if resolved.name in EXISTS_IF_SET:
                missing = f"no such directory, and {missing}"
            never_set.append(("!! ", resolved.name, value, missing))
        else:
            defaults.append(("-- ", resolved.name, value, resolved.description))

    if chosen:
        lines.append("  Set for this deployment")
        lines += _settings_rows(chosen)
        lines.append("")

    if never_set:
        lines.append(
            f"  NEVER SET -- {len(never_set)} committed placeholders. "
            f"A run would use these as they stand, and fail.")
        lines += _settings_rows(never_set)
        lines.append("")

    if unneeded:
        lines.append("  NOT NEEDED HERE -- placeholders only a scheduler reads")
        lines += _settings_rows(unneeded)
        lines.append("")

    lines.append(
        f"  COMMITTED DEFAULTS -- {len(defaults)} values nobody here chose. "
        f"Sensible starting")
    lines.append(
        "  points, not measurements of your work; a config file changes any of them.")
    lines += _settings_rows(defaults)

    return lines, [row[1] for row in never_set], not never_set


def _where_alignments_run(provider, executor) -> str:
    if executor is not None and not executor.has_scheduler:
        return "inline, on this machine"
    if provider.needs_compute_node:
        return "as its own Slurm job, which Stage B waits for"
    return "inline on the login node"


def execution_report(selected) -> Tuple[List[str], bool]:
    """Every executor, whether it would work here, and which one a run uses.

    Returns (lines, ok). Not ok only when no executor at all is usable --
    which, since `local` always is, means one was named that is not.
    """
    from ln3d_pipeline import executors
    from ln3d_pipeline.config import cluster_settings
    from ln3d_pipeline.executors.local import visible_gpus

    lines = ["How cases are run"]
    rows = []
    for executor in executors.EXECUTORS.values():
        state = executor.availability()
        detail = executor.description + (f"; {state.detail}" if state.detail else "")
        rows.append((executor.name, detail, state.status, state.installed))

    setting = str(cluster_settings.EXECUTOR).strip().lower()
    if selected is None:
        rows.append(("selected", f"executor = {setting}, and that cannot run here",
                     "FAILED", False))
        return lines + _render(rows), False

    how = ("farms are submitted to Slurm; Stage C and D are chained behind them as jobs"
           if selected.has_scheduler else
           "every stage runs on this machine, in the foreground, until the QA report")
    prefix = "auto picked it: " if setting == executors.AUTO else ""
    rows.append(("selected", prefix + how, selected.name, True))
    lines += _render(rows)

    if setting == executors.AUTO and selected.name == "slurm" and has_module_system():
        lines.append("  -- META-Farm is not in MODULES, so plain Slurm arrays are used; "
                     "add meta-farm to MODULES for load balancing.")
    if not selected.has_scheduler and not visible_gpus() \
            and not int(cluster_settings.LOCAL_WORKERS or 0):
        lines.append("  !! No GPU is visible, so Boltz-2 and AlphaFold2 farms would be refused "
                     "at Stage B.")
        lines.append("     Prepare and check inputs here (ln3dp-check), fold elsewhere -- or set "
                     "LN3DP_LOCAL_WORKERS to run anyway.")
    return lines, True


def report() -> Tuple[List[str], bool]:
    """Build the report. Returns (lines, everything_required_present)."""
    from ln3d_pipeline import msa
    from ln3d_pipeline.connectors import all_connectors, distribution_version

    lines: List[str] = ["Ln3DP environment check", ""]
    complete = True

    selected_executor = _selected_executor()
    settings_lines, never_set, settings_ok = settings_report(
        needs_scheduler=selected_executor is None or selected_executor.has_scheduler)
    if not settings_ok:
        complete = False
        lines += [
            f"  !! {len(never_set)} settings have never been set here: "
            f"{', '.join(never_set)}.",
            "     A run would use the committed placeholders, which are not valid",
            '     anywhere. See "Settings" at the end of this report.',
            "",
        ]

    lines.append("Core -- needed for any run")
    core_rows = []
    core_missing = []
    for distribution, detail in CORE:
        found = distribution_version(distribution)
        if found is None:
            complete = False
            core_missing.append(distribution)
        core_rows.append((distribution, detail, found or "MISSING", found is not None))
    lines += _render(core_rows)
    lines.append("")

    lines.append("Connectors -- external tools, installed separately")
    connector_rows = []
    # Core first: without these nothing runs at all, so they belong at the
    # top of the list of things to do, not after six optional tools.
    remedies = core_remedies(core_missing)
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

    execution_lines, execution_ok = execution_report(selected_executor)
    lines += execution_lines
    complete = complete and execution_ok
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
            + _where_alignments_run(selected, selected_executor),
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
    lines.append("")

    # Last of the sections, because it is the longest and because what
    # comes before it answers "can this machine run Ln3DP at all", where
    # this answers "and would it run *your* work".
    lines += settings_lines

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

    try:
        lines, complete = report()
    except ConfigError as exc:
        # Exits 1 even without --strict, unlike everything else here. A
        # missing package leaves a report that is still worth reading; an
        # unusable config file leaves no report at all, because every
        # command reads those settings before it does anything.
        print("Ln3DP environment check\n")
        print("  !! The config file cannot be used as written:\n")
        print("\n".join(f"     {line}" for line in str(exc).splitlines()))
        print("\n  Nothing else could be checked. Fix the file, or point")
        print("  LN3DP_CONFIG at a different one.")
        return 1

    print("\n".join(lines))
    return 0 if complete or not args.strict else 1


if __name__ == "__main__":
    sys.exit(main())
