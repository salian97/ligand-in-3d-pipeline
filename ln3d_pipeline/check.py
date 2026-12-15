"""
Check an input database without running anything.

    ln3dp-check my_pairs.xlsx
    python -m ln3d_pipeline.check my_pairs.xlsx          # equivalent
    ln3dp-check 'mysql+pymysql://user@host/drugbank' --sql-query extract.sql

Answers one question: **if I started a run with this file, what would
happen?** How many pairs would be modelled, how many would be dropped and
why, which backend each would go to, and whether anything is wrong with the
file itself. It reads the source, writes nothing outside a temporary
directory it then deletes, and takes seconds.

Why this exists as its own command: until now the only way to find out that
400 rows carry unreadable SMILES was to start a real run, which creates a run
directory, generates every YAML and computes conformer ensembles before
saying so. For a large or unfamiliar database that is a slow and littered way
to ask a cheap question.

**It reuses the real Stage A chain rather than reimplementing the rules.**
Same `load_source`, same InChI conversion, same type resolution, same
`apply_filters`, same routing table. A checker with its own copy of the rules
would drift from the pipeline and then confidently report the wrong answer --
which is worse than having no checker, because people would trust it.

Exit codes, so this is usable in a script:

    0   at least one pair would be modelled
    1   nothing would be modelled, or the input is unusable as it stands
"""

import argparse
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List, Optional, Tuple

from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.parsers import load_source, order_columns, redact
from ln3d_pipeline.run_ledger import RunLedger
from ln3d_pipeline.retrieve import COVERAGE_BANDS
from ln3d_pipeline.schema import (
    LIGAND_ID_COLUMN,
    LIGAND_TYPE_COLUMN,
    TARGET_ID_COLUMN,
    TARGET_SEQUENCE_COLUMN,
    resolve_ligand_type,
)

#: How many example identifiers to show per drop reason. Enough to go and
#: look at one, not enough to bury the summary.
EXAMPLES_PER_REASON = 3

#: Ligand types that put a second protein chain in the same structure, so
#: that the alignment has chains to pair. Everything else is one protein
#: plus something that is not a protein, where pairing does not arise.
PAIRED_LIGAND_TYPES = frozenset({"protein", "antibody"})


@dataclass
class CheckReport:
    """What a check found. Structured so tests assert on values, not on
    printed text, and so another tool could consume it."""

    source: str
    rows_read: int = 0
    would_run: int = 0
    distinct_targets: int = 0
    distinct_ligands: int = 0

    ligand_types: Dict[str, int] = field(default_factory=dict)
    backends: Dict[str, int] = field(default_factory=dict)
    #: label -> why nothing will run it, so the report can explain a refusal
    #: rather than only count it.
    routing_reasons: Dict[str, str] = field(default_factory=dict)
    unroutable: Dict[str, int] = field(default_factory=dict)
    #: antibody format -> how many rows, so a user can see why a nanobody
    #: went to Boltz-2 rather than having to read the routing table.
    antibody_formats: Dict[str, int] = field(default_factory=dict)
    #: Rows whose epitope the run will not use, because a single-domain
    #: antibody stays on Boltz-2. Reported so supplied information is never
    #: discarded silently.
    unused_epitopes: int = 0

    #: reason -> (count, example "ligand/target" identifiers)
    dropped: Dict[str, Tuple[int, List[str]]] = field(default_factory=dict)

    smiles_from_inchi: int = 0
    unreadable_inchi: int = 0

    #: Protein lengths, for the cost question. Sequence length drives both
    #: runtime and peak memory, so a summary without it hides the thing that
    #: decides whether a run fits.
    longest_target: int = 0
    median_target: int = 0
    #: Every target's length, sorted. A median and a maximum describe a
    #: distribution only if it is well behaved, and these are not: cost
    #: scales with length and real databases have long tails, so anything
    #: projecting cost needs the whole shape. `ln3dp-estimate` bands on it.
    target_lengths: list = field(default_factory=list)
    over_length: int = 0

    duplicate_pairs: int = 0
    unique_small_molecules: int = 0

    #: Which MSA provider a run started now would use, and what follows from
    #: that. A property of the deployment rather than of the input, reported
    #: here because it decides both the shape of the run (a local search
    #: becomes its own Slurm job) and the quality of one class of case.
    msa_provider: str = ""
    msa_runs_as_a_job: bool = False
    msa_pairs_chains: bool = True
    #: Rows that would be co-folded as a complex of two or more protein
    #: chains, where chain pairing is what the alignment is for. Counted so
    #: a provider that cannot pair is a number rather than a caveat.
    paired_complex_rows: int = 0

    #: Set only with --online. compound -> list of fields that disagree with
    #: PubChem. Advisory: a disagreement is a fact about the database and a
    #: curation decision for whoever maintains it, so it never makes an input
    #: "unusable" and never appears in `problems`.
    metadata_disagreements: Dict[str, List[str]] = field(default_factory=dict)
    compounds_checked: int = 0

    #: Set only with --structures. The section 2.4 hierarchy's coverage of
    #: this dataset -- see retrieve.coverage_report for the shape. Advisory
    #: for the same reason as the PubChem check: a target with no solved
    #: structure is predicted rather than skipped, so it is never a problem.
    structure_coverage: Dict[str, object] = field(default_factory=dict)
    structures_sampled: int = 0

    problems: List[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return self.would_run > 0 and not self.problems


def check(source, *, sql_query: Optional[str] = None,
          use_ledger: bool = True, online: bool = False,
          structures: bool = False, structure_sample: Optional[int] = None,
          structure_workers: int = 4) -> CheckReport:
    """Run the Stage A chain against `source` and report, writing nothing.

    The temporary directory exists because BoltzYAMLGenerator reads its input
    from a path -- it is an implementation detail of reuse, not a place
    anything is kept. Nothing is generated inside it: the walk stops short of
    `generator.generate()`, which is the expensive part.
    """
    from ln3d_pipeline.filtering import apply_filters, fill_smiles_from_inchi
    from ln3d_pipeline.framework.config import BoltzConfig
    from ln3d_pipeline.framework.yaml_generator import BoltzYAMLGenerator
    from ln3d_pipeline.schema import (
        LIGAND_CCD_COLUMN,
        LIGAND_SEQUENCE_COLUMN,
        LIGAND_SMILES_COLUMN,
    )

    report = CheckReport(source=redact(str(source)))
    _record_msa_provider(report)

    try:
        frame = load_source(source, query=sql_query)
    except Exception as exc:  # noqa: BLE001 - the message is the deliverable
        report.problems.append(f"could not read the input: {exc}")
        return report

    report.rows_read = len(frame)
    if report.rows_read == 0:
        report.problems.append("the input has no rows")
        return report

    frame, report.smiles_from_inchi, report.unreadable_inchi = fill_smiles_from_inchi(frame)

    resolved = [resolve_ligand_type(row) for row in frame.to_dict("records")]
    frame[LIGAND_TYPE_COLUMN] = [t.value if t is not None else "" for t in resolved]
    frame = order_columns(frame)
    report.ligand_types = dict(Counter(t.value if t else "(undetermined)" for t in resolved))

    # Duplicates are worth naming before anything else: the ledger is keyed on
    # (ligand, target), so a file with the same pair twice silently models it
    # once and the row counts stop adding up.
    pairs = list(zip(frame.get(LIGAND_ID_COLUMN, []), frame.get(TARGET_ID_COLUMN, [])))
    report.duplicate_pairs = len(pairs) - len(set(pairs))

    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        input_csv = work / "input.csv"
        frame.to_csv(input_csv, index=False)

        config = BoltzConfig(
            input_csv=str(input_csv), output_dir=str(work), yaml_output_dir="yamls",
            protein_id_column=TARGET_ID_COLUMN, protein_seq_column=TARGET_SEQUENCE_COLUMN,
            ligand_id_column=LIGAND_ID_COLUMN, ligand_smiles_column=LIGAND_SMILES_COLUMN,
            ligand_type_column=LIGAND_TYPE_COLUMN,
            ligand_sequence_column=LIGAND_SEQUENCE_COLUMN,
            ligand_ccd_column=LIGAND_CCD_COLUMN,
            enable_msa=False, verbose=False,
        )

        # "Ignore the ledger" is an *empty* ledger, not a missing one.
        # apply_filters requires a real RunLedger and calls is_settled on it;
        # passing None raises inside the filter, which this function would
        # then report as though the input were at fault. A RunLedger pointed
        # at a path that does not exist loads no rows and settles nothing,
        # which is the behaviour wanted here and keeps the code path
        # identical to a real run's.
        ledger_path = (
            cluster_settings.RUN_LEDGER_PATH if use_ledger else work / "no_ledger.csv"
        )

        try:
            generator = BoltzYAMLGenerator(config).load_data().filter_data()
            apply_filters(
                generator.data_processor,
                max_protein_length=cluster_settings.MAX_PROTEIN_LENGTH,
                run_ledger=RunLedger(ledger_path),
            )
        except Exception as exc:  # noqa: BLE001
            report.problems.append(str(exc))
            return report

        _summarise_drops(generator.data_processor, report)
        survivors = generator.data_processor.get_data()

    _summarise_survivors(survivors, report)
    if online and report.would_run:
        _cross_check_metadata(survivors, report)
    if structures and report.would_run:
        _survey_structures(survivors, report, structure_sample, structure_workers)
    return report


def _record_msa_provider(report: CheckReport) -> None:
    """Which provider a run started now would use.

    Asked before the input is even read, because it is a fact about this
    machine and it decides what a run does: the ColabFold server runs
    inline on a login node, while a local MMseqs2 search becomes its own
    Slurm job with Stage B held behind it.

    A provider named explicitly and not installed is a *problem*, not a
    note. `resolve_provider` raises exactly then -- `auto` always resolves
    -- and a run configured that way does not degrade, it refuses to
    start. Saying so in seconds is this command's whole purpose.
    """
    from ln3d_pipeline import msa

    try:
        provider = msa.resolve_provider()
    except msa.MsaError as exc:
        report.problems.append(
            f"{str(exc).splitlines()[0]} (run `ln3dp-doctor` for the remedy)"
        )
        return
    report.msa_provider = provider.name
    report.msa_runs_as_a_job = provider.needs_compute_node
    report.msa_pairs_chains = provider.pairs_chains


def _survey_structures(frame, report: CheckReport, sample: Optional[int],
                       workers: int) -> None:
    """How well the section 2.4 hierarchy already covers these targets.

    Answers "could we skip prediction for this dataset?" before committing
    a GPU allocation to finding out. Surveys the targets that would
    *actually be modelled* -- the frame after filtering -- rather than every
    row in the file, so the answer describes the run you would get.

    Nothing is downloaded. The question is what exists, not what we hold,
    and pulling gigabytes from a public archive to count them would be rude
    as well as slow.

    Advisory, like the PubChem check: a target with no solved structure gets
    predicted, which is the pipeline working normally. So this never makes an
    input unusable and never appears in `problems`.
    """
    try:
        from ln3d_pipeline.retrieve import coverage_report, resolve_many
    except ImportError:
        return

    targets: Dict[str, str] = {}
    for target_id, sequence in zip(
        frame[TARGET_ID_COLUMN], frame[TARGET_SEQUENCE_COLUMN].fillna("")
    ):
        key = str(target_id or "").strip()
        if key and key not in targets:
            targets[key] = str(sequence or "").strip()

    if sample is not None and sample < len(targets):
        # Deterministic rather than random: the same input must give the
        # same answer twice, or nobody can tell a real change in coverage
        # from the sampler's mood.
        targets = dict(sorted(targets.items())[:sample])

    report.structures_sampled = len(targets)
    try:
        results = resolve_many(targets, None, workers=workers, download=False)
    except Exception:  # noqa: BLE001 - an unreachable service is not a bad input
        return
    report.structure_coverage = coverage_report(results)


def _cross_check_metadata(frame, report: CheckReport) -> None:
    """Compare declared ligand chemistry against PubChem (section 2.2).

    Opt-in, because it costs one request per distinct compound while every
    other check here costs nothing. Failures are swallowed: an unreachable
    service means this input simply was not cross-checked, which must not
    turn a usable database into an unusable one.
    """
    try:
        from ln3d_pipeline.connectors.metadata import check_frame
    except ImportError:
        return

    try:
        findings = check_frame(frame)
    except Exception as exc:  # noqa: BLE001
        report.problems.append(f"(advisory) PubChem cross-check unavailable: {exc}")
        return

    report.compounds_checked = len(findings)
    report.metadata_disagreements = {
        compound: [c.field for c in checks if c.is_problem]
        for compound, checks in findings.items()
        if any(c.is_problem for c in checks)
    }


def _summarise_drops(data_processor, report: CheckReport) -> None:
    grouped: Dict[str, List[str]] = defaultdict(list)
    for entry in data_processor.dropped_log:
        row = entry["row"]
        grouped[entry["reason"]].append(
            f"{row.get(LIGAND_ID_COLUMN, '?')}/{row.get(TARGET_ID_COLUMN, '?')}"
        )
    report.dropped = {
        reason: (len(ids), ids[:EXAMPLES_PER_REASON])
        for reason, ids in sorted(grouped.items(), key=lambda kv: -len(kv[1]))
    }


def _summarise_survivors(frame, report: CheckReport) -> None:
    from ln3d_pipeline.connectors import resolve_backend
    from ln3d_pipeline.schema import (
        LIGAND_SEQUENCE_COLUMN,
        LIGAND_TYPE_COLUMN as _LIGAND_TYPE_COLUMN,
        EPITOPE_COLUMN,
        PREDICTION_BACKEND_COLUMN,
        antibody_format,
        epitope_known,
    )

    report.would_run = len(frame)
    if report.would_run == 0:
        return

    report.distinct_targets = frame[TARGET_ID_COLUMN].nunique()
    report.distinct_ligands = frame[LIGAND_ID_COLUMN].nunique()

    # Counted per (ligand type, requested backend), because a row can now
    # name its own backend and a type alone no longer settles the route.
    # Catching an impossible pairing here is the point of this command: a
    # user asking AlphaFold2 to model a small molecule has asked for
    # something that does not exist, and should be told in seconds rather
    # than by a farm job failing hours in.
    if PREDICTION_BACKEND_COLUMN in frame.columns:
        requested = frame[PREDICTION_BACKEND_COLUMN].fillna("").astype(str).str.strip()
    else:
        requested = frame[LIGAND_TYPE_COLUMN].map(lambda _: "")

    # Antibodies carry two more parts of the key: what the antibody is, and
    # whether the row knows an epitope. Both are derived exactly the way
    # Stage A derives them, so the report says what the run would actually
    # do -- a checker with its own copy of the rules drifts and then
    # confidently reports the wrong backend, which is worse than no checker.
    if LIGAND_SEQUENCE_COLUMN in frame.columns:
        sequences = frame[LIGAND_SEQUENCE_COLUMN].fillna("").astype(str)
    else:
        sequences = frame[LIGAND_TYPE_COLUMN].map(lambda _: "")
    formats = [
        antibody_format({_LIGAND_TYPE_COLUMN: kind, LIGAND_SEQUENCE_COLUMN: sequence})
        for kind, sequence in zip(frame[LIGAND_TYPE_COLUMN].fillna(""), sequences)
    ]

    if EPITOPE_COLUMN in frame.columns:
        epitopes = [
            epitope_known({EPITOPE_COLUMN: cell})
            for cell in frame[EPITOPE_COLUMN].fillna("").astype(str)
        ]
    else:
        epitopes = [False] * len(frame)

    # A single-domain antibody stays on Boltz-2 even when the row names an
    # epitope, so that epitope goes unused. Counting those rows here is the
    # whole reason this is reported rather than dropped: the user supplied
    # information the run will ignore, and silently ignoring supplied
    # information is the failure mode this pipeline keeps finding.
    report.unused_epitopes = sum(
        1 for fmt, has in zip(formats, epitopes)
        if has and fmt == "single_domain"
    )

    backends: Counter = Counter()
    unroutable: Counter = Counter()
    reasons: Dict[str, str] = {}
    pairs = Counter(
        zip(frame[LIGAND_TYPE_COLUMN].fillna(""), requested, formats, epitopes)
    )
    for (ligand_type, wanted, fmt, has_epitope), count in pairs.items():
        predictor, reason = resolve_backend(ligand_type, wanted, fmt, has_epitope)
        label = f"{ligand_type or '(undetermined)'}"
        if fmt:
            label += f" ({fmt.replace('_', '-')})"
            if str(ligand_type) == "antibody":
                label += ", epitope known" if has_epitope else ", no epitope"
        if wanted:
            label += f" -> {wanted}"
        if predictor is None:
            unroutable[label] += count
            reasons[label] = reason
        else:
            backends[predictor.name] += count
            # A protein or antibody ligand means two or more protein chains
            # co-folded together, and pairing those chains' alignments is
            # what multimer accuracy rests on. A docking backend is not
            # counted: it consumes structures someone else folded and takes
            # no alignment at all.
            if (str(ligand_type) in PAIRED_LIGAND_TYPES
                    and predictor.produces_structures_for_docking):
                report.paired_complex_rows += count
    # A backend we can route to but cannot yet run takes down the whole run
    # at Stage B, because write_runner is called once per farm rather than
    # once per case. So this is a blocking problem, not a note: the point of
    # this command is to say so in seconds instead of after Stage A has
    # written every YAML.
    from ln3d_pipeline.connectors import PREDICTORS

    for name, count in sorted(backends.items()):
        predictor = PREDICTORS.get(name)
        if predictor is not None and not getattr(predictor, "runner_implemented", True):
            report.problems.append(
                f"{count} row(s) route to {name!r}, which cannot run yet: its farm "
                f"runner is not implemented. This would fail the ENTIRE run at "
                f"Stage B, not just those rows."
            )

    report.antibody_formats = dict(Counter(f for f in formats if f))
    report.backends = dict(backends)
    report.unroutable = dict(unroutable)
    report.routing_reasons = reasons
    if unroutable:
        report.problems.extend(
            f"{label}: {reasons[label]}" for label in sorted(unroutable)
        )

    lengths = sorted(len(str(s)) for s in frame[TARGET_SEQUENCE_COLUMN].fillna(""))
    if lengths:
        report.target_lengths = lengths
        report.longest_target = lengths[-1]
        report.median_target = lengths[len(lengths) // 2]
        report.over_length = sum(
            1 for n in lengths if n > cluster_settings.MAX_PROTEIN_LENGTH
        )

    small = frame[frame[LIGAND_TYPE_COLUMN] == "small_molecule"]
    report.unique_small_molecules = small[LIGAND_ID_COLUMN].nunique() if len(small) else 0


def render(report: CheckReport) -> List[str]:
    """The report as printable lines."""
    lines = [f"Ln3DP input check: {report.source}", ""]

    if report.problems and report.rows_read == 0:
        lines += ["  " + p for p in report.problems]
        return lines

    lines.append(f"  {report.rows_read:>8} rows read")
    lines.append(f"  {report.would_run:>8} would be modelled")
    if report.would_run:
        lines.append(
            f"           across {report.distinct_targets} targets "
            f"and {report.distinct_ligands} ligands"
        )
    lines.append("")

    if report.ligand_types:
        lines.append("Ligand types found")
        for name, count in sorted(report.ligand_types.items(), key=lambda kv: -kv[1]):
            lines.append(f"  {count:>8}  {name}")
        lines.append("")

    if report.backends or report.unroutable:
        lines.append("Where they would be sent")
        for name, count in sorted(report.backends.items(), key=lambda kv: -kv[1]):
            lines.append(f"  {count:>8}  {name}")
        for fmt, count in sorted(report.antibody_formats.items()):
            # Deliberately does NOT name a backend. Which one a conventional
            # antibody goes to depends on whether its row knows an epitope,
            # and the per-backend counts above already say where they went.
            # An earlier version printed "conventional -> HADDOCK3" flatly,
            # which stopped being true the moment routing became
            # information-conditional.
            lines.append(
                f"  {count:>8}  of those are {fmt.replace('_', '-')} antibodies"
            )
        if report.unused_epitopes:
            lines.append(
                f"  {report.unused_epitopes:>8}  single-domain antibody rows name an "
                f"epitope that will NOT be used"
            )
            lines.append(
                "            single-domain antibodies stay on Boltz-2, which takes "
                "no restraints"
            )
        for name, count in sorted(report.unroutable.items()):
            lines.append(f"  {count:>8}  {name}  -- NOTHING WILL RUN THIS")
            why = report.routing_reasons.get(name, "")
            if why:
                lines.append(f"            {why}")
        lines.append("")

    if report.dropped:
        total = sum(n for n, _ in report.dropped.values())
        lines.append(f"Dropped before modelling ({total} rows)")
        for reason, (count, examples) in report.dropped.items():
            lines.append(f"  {count:>8}  {reason}")
            if examples:
                lines.append(f"            e.g. {', '.join(examples)}")
        lines.append("")

    if report.would_run and report.msa_provider:
        lines.append("Where alignments would come from")
        where = (
            "as its own Slurm job, with Stage B held behind it"
            if report.msa_runs_as_a_job
            else "inline on the login node"
        )
        lines.append(f"  {report.msa_provider}, running {where}")
        # Not a problem and not a note: a number, in the same column as
        # every other count, because it is a property of THIS input met
        # with THIS deployment. The same provider is perfectly correct for
        # an input with no complexes in it.
        if not report.msa_pairs_chains and report.paired_complex_rows:
            lines.append(
                f"  {report.paired_complex_rows:>8}  multi-protein complexes would be "
                f"paired from an alignment that carries no taxonomy"
            )
            lines.append(
                "            chain pairing is what a complex's alignment is for; "
                "a3m loses it"
            )
            lines.append(
                "            set LN3DP_MSA_PROVIDER=colabfold for these, or accept "
                "it knowingly"
            )
        lines.append("")

    if report.would_run:
        lines.append("Cost drivers")
        lines.append(
            f"  target sequence length: median {report.median_target}, "
            f"longest {report.longest_target}"
            f"  (limit {cluster_settings.MAX_PROTEIN_LENGTH})"
        )
        if report.unique_small_molecules:
            lines.append(
                f"  conformer ensembles to build: {report.unique_small_molecules} "
                f"(one per unique small molecule, not per pair)"
            )
        lines.append("")

    notes = []
    if report.smiles_from_inchi:
        notes.append(f"{report.smiles_from_inchi} SMILES were derived from InChI")
    if report.unreadable_inchi:
        notes.append(f"{report.unreadable_inchi} InChI strings could not be read")
    if report.duplicate_pairs:
        notes.append(
            f"{report.duplicate_pairs} duplicate ligand/target pairs "
            f"(each would be modelled once)"
        )
    if report.over_length:
        notes.append(f"{report.over_length} targets exceed the length limit")
    if notes:
        lines.append("Worth knowing")
        lines += [f"  - {n}" for n in notes]
        lines.append("")

    if report.compounds_checked:
        lines.append("Cross-checked against PubChem")
        disagreeing = len(report.metadata_disagreements)
        lines.append(f"  {report.compounds_checked:>8} distinct compounds looked up")
        lines.append(f"  {disagreeing:>8} disagree with PubChem on at least one field")
        for compound, fields in list(report.metadata_disagreements.items())[:5]:
            lines.append(f"            {compound}: {', '.join(fields)}")
        if disagreeing:
            lines.append(
                "            (advisory -- what to do about these is a curation"
                " decision, so nothing was changed)"
            )
        lines.append("")

    coverage = report.structure_coverage
    if coverage:
        total = coverage["surveyed"] or 1
        resolved = coverage["resolved"]
        lines.append("Structure availability (paper section 2.4)")
        scope = "targets" if report.structures_sampled >= report.distinct_targets \
            else f"of {report.distinct_targets} targets, sampled"
        lines.append(f"  {coverage['surveyed']:>8}  {scope} surveyed")
        lines.append(
            f"  {resolved:>8}  already have a structure "
            f"({100 * resolved / total:.1f}%)"
        )
        if coverage["unresolved"]:
            lines.append(
                f"  {coverage['unresolved']:>8}  have none, and would be predicted"
            )
        if coverage["sources"]:
            lines.append("  Where they come from")
            for name, count in sorted(coverage["sources"].items(), key=lambda kv: -kv[1]):
                lines.append(
                    f"  {count:>8}  {name}  ({100 * count / total:.1f}%)"
                )
        if coverage["median_coverage"] is not None:
            lines.append("  How much of each target the structure covers")
            lines.append(
                f"            median {100 * coverage['median_coverage']:.1f}%, "
                f"mean {100 * coverage['mean_coverage']:.1f}%"
            )
            for name, _, _ in COVERAGE_BANDS:
                count = coverage["bands"].get(name, 0)
                if count:
                    lines.append(f"  {count:>8}  {name}")
            lines.append(
                "            (a structure exists and a structure is usable are"
                " different questions;"
            )
            lines.append(
                "             nothing is discarded on coverage -- what matters is"
                " whether the"
            )
            lines.append(
                "             binding site is present, which this cannot know)"
            )
        if coverage["judged_against_uniprot"]:
            lines.append(
                f"            {coverage['judged_against_uniprot']} judged against the"
                f" canonical UniProt sequence,"
            )
            lines.append(
                "            because the input declared no Target Sequence for them"
            )
        if coverage["unchecked"]:
            lines.append(
                f"  {coverage['unchecked']:>8}  found, but coverage could not be"
                f" judged at all"
            )
        lines.append("")

    if report.problems:
        lines.append("Problems")
        lines += [f"  - {p}" for p in report.problems]
        lines.append("")

    lines.append(
        "This input is ready to run." if report.usable
        else "This input would not produce a usable run as it stands."
    )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check an input database without running anything.",
        epilog="Exits 0 if at least one pair would be modelled, 1 otherwise.",
    )
    parser.add_argument("source", help="Input file (.csv/.tsv/.json/.xml/.xlsx) or a database URL")
    parser.add_argument("--sql-query", default=None, help="SQL file, when source is a database URL")
    parser.add_argument(
        "--ignore-ledger", action="store_true",
        help="Count pairs already settled in previous runs as runnable",
    )
    parser.add_argument(
        "--online", action="store_true",
        help="Also cross-check ligand chemistry against PubChem. Needs internet, "
             "so a login node rather than a compute node. One request per "
             "distinct compound.",
    )
    parser.add_argument(
        "--structures", action="store_true",
        help="Also survey how many targets already have a structure, walking "
             "the section 2.4 hierarchy (PDB, then AlphaFold DB, then "
             "SWISS-MODEL). Needs internet. Nothing is downloaded. Expect "
             "roughly a minute per 50 targets -- use --structure-sample on a "
             "large dataset.",
    )
    parser.add_argument(
        "--structure-sample", type=int, default=None, metavar="N",
        help="Survey only N targets rather than all of them. The sample is "
             "deterministic, so the same input gives the same answer twice.",
    )
    parser.add_argument(
        "--structure-workers", type=int, default=4, metavar="N",
        help="Parallel lookups for --structures (default 4). These are free "
             "public services; please do not raise it much.",
    )
    parser.add_argument(
        "--filtered-out", type=Path, default=None,
        help="Also write the full list of dropped rows to this CSV",
    )
    args = parser.parse_args()

    report = check(args.source, sql_query=args.sql_query,
                   use_ledger=not args.ignore_ledger, online=args.online,
                   structures=args.structures,
                   structure_sample=args.structure_sample,
                   structure_workers=args.structure_workers)
    print("\n".join(render(report)))

    if args.filtered_out and report.dropped:
        _write_dropped(report, args.filtered_out)
        print(f"\nFull list of dropped rows: {args.filtered_out}")

    # `usable`, not `would_run`. A row counted in would_run has survived
    # filtering, which is not the same as having somewhere to go: a row whose
    # requested backend cannot model it stops the generator outright. Exiting
    # 0 while printing "would not produce a usable run" told a script the
    # opposite of what it told a reader.
    return 0 if report.usable else 1


def _write_dropped(report: CheckReport, path: Path) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["reason", "count", "examples"])
        for reason, (count, examples) in report.dropped.items():
            writer.writerow([reason, count, "; ".join(examples)])


if __name__ == "__main__":
    sys.exit(main())
