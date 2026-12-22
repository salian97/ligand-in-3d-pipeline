"""
Concrete ligand/target filter rules, applied in Stage A before YAML
generation.

Every rejected row is logged with a reason via DataProcessor.drop_where, and
the log is written out as filtered_out.csv — replacing the old workflow's
approach of encoding a single rule in a filename (serag_errors_no_period.csv)
with a structured, multi-rule, auditable record.

Runtime/environment failures (GPU OOM, MSA server errors) are deliberately
NOT handled here — those are classified at retry time by
ln3d_pipeline.config.retry_policy, not rejected upfront, since they're not properties of
the input row.
"""

import csv
from pathlib import Path

#: RDKit is a hard requirement here, and the default failure is unhelpful on a
#: cluster: a bare `ModuleNotFoundError: No module named 'rdkit'` repeated once
#: per test gives no hint that the fix is one `module load`. Two people lost
#: time to exactly that on 2026-12-08, so the import says what to do.
_RDKIT_REMEDY = (
    "RDKit is required by this module and is not importable.\n"
    "  On an Alliance cluster:  module load rdkit/2024.09.6\n"
    "  Anywhere else:           pip install rdkit\n"
    "  Careful: `module load ... | something` silently does nothing -- a pipe\n"
    "  runs module in a subshell, so the environment changes are discarded.\n"
    "  Use a redirection (>/dev/null) if you want to quieten it."
)

try:
    from rdkit import Chem
except ModuleNotFoundError as _exc:  # pragma: no cover - env specific
    raise ModuleNotFoundError(_RDKIT_REMEDY) from _exc

from ln3d_pipeline.framework.data_processor import DataProcessor
from ln3d_pipeline.run_ledger import RunLedger
from ln3d_pipeline.schema import (
    LIGAND_CCD_COLUMN,
    LIGAND_ID_COLUMN,
    LIGAND_INCHI_COLUMN,
    LIGAND_SMILES_COLUMN,
    TARGET_ID_COLUMN,
    TARGET_SEQUENCE_COLUMN,
    LigandType,
    required_ligand_columns,
    resolve_ligand_type,
)


def fill_smiles_from_inchi(frame):
    """Give small-molecule rows that carry only an InChI an equivalent SMILES.

    The schema accepts an InChI as a ligand representation, but Boltz accepts
    only SMILES or a CCD code, so without this a row the schema calls valid
    would reach the YAML generator with nothing it can build. Rows that
    already have a SMILES or a CCD code are untouched, and an InChI RDKit
    cannot read is left alone to be reported by the representation filter.

    Returns (frame, n_converted, n_unreadable).
    """
    if LIGAND_INCHI_COLUMN not in frame.columns:
        return frame, 0, 0
    if LIGAND_SMILES_COLUMN not in frame.columns:
        frame[LIGAND_SMILES_COLUMN] = ""

    converted = unreadable = 0
    for index, row in frame.iterrows():
        if str(row.get(LIGAND_SMILES_COLUMN, "") or "").strip():
            continue
        if str(row.get(LIGAND_CCD_COLUMN, "") or "").strip():
            continue
        inchi = str(row.get(LIGAND_INCHI_COLUMN, "") or "").strip()
        if not inchi:
            continue
        mol = Chem.MolFromInchi(inchi)
        if mol is None:
            unreadable += 1
            continue
        frame.at[index, LIGAND_SMILES_COLUMN] = Chem.MolToSmiles(mol)
        converted += 1
    return frame, converted, unreadable


def _is_invalid_smiles(smiles) -> bool:
    if smiles is None or (isinstance(smiles, float)):  # NaN
        return True
    return Chem.MolFromSmiles(str(smiles)) is None


def _unreadable_modifications(cell) -> bool:
    """Whether a modifications cell cannot be read at all."""
    from ln3d_pipeline.schema import modifications_by_chain

    try:
        modifications_by_chain(cell)
    except ValueError:
        return True
    return False


def apply_filters(
    data_processor: DataProcessor,
    *,
    max_protein_length: int,
    run_ledger: RunLedger,
) -> DataProcessor:
    """
    Apply the full filter rule set to a loaded DataProcessor, in order.

    Rule 1 (required columns non-blank) is expected to already have been
    applied via data_processor.remove_invalid_rows(REQUIRED_COLUMNS) by the
    caller (Stage A), since that's existing framework behavior, not a new
    rule introduced by this project.
    """
    data_processor.drop_where(
        TARGET_SEQUENCE_COLUMN,
        lambda seq: "." in str(seq),
        "protein sequence contains '.'",
    )

    data_processor.drop_where(
        TARGET_SEQUENCE_COLUMN,
        lambda seq: len(str(seq)) > max_protein_length,
        f"protein sequence longer than {max_protein_length} residues",
    )

    # A row must carry the representation its ligand type calls for before
    # anything can be built from it. Checked here, with a reason, rather than
    # left to fail in the YAML generator, where it would be a crash.
    _drop_without_ligand_representation(data_processor)

    # Modified residues, for exactly that reason. An unreadable cell is a
    # curator's typo in one row, and the YAML generator has no per-row
    # recovery: raising there would stop Stage A for every other row in the
    # file. Only the *shape* is checked here -- whether a position fits its
    # sequence depends on the sequence, so the generator still checks that.
    from ln3d_pipeline.schema import (
        LIGAND_MODIFICATIONS_COLUMN, TARGET_MODIFICATIONS_COLUMN,
    )
    for column in (LIGAND_MODIFICATIONS_COLUMN, TARGET_MODIFICATIONS_COLUMN):
        # Guarded: drop_where raises on a column that is not there, and these
        # two are optional -- almost no input carries either.
        if column not in data_processor.df.columns:
            continue
        data_processor.drop_where(
            column,
            _unreadable_modifications,
            f"{column} is not readable as position:CCD items "
            f"(e.g. '3:OMU', '1-5:UPS', or '3:OMU | 1:OMC' for two chains)",
        )

    # Only rows that actually use a SMILES are asked to have a parseable one:
    # a protein, nucleic-acid or CCD ligand has no SMILES to parse.
    _drop_unparseable_smiles(data_processor)

    # Rule 5 needs both DrugBank ID and UniProt ID together, which
    # drop_where (single-column) can't express directly — see
    # _drop_already_settled below.
    _drop_already_settled(data_processor, run_ledger)

    return data_processor


def _drop_without_ligand_representation(data_processor: DataProcessor) -> None:
    """Drop rows whose ligand type has no representation to build from.

    A small molecule needs a SMILES, a CCD code or an InChI; a protein,
    antibody, DNA or RNA ligand needs a sequence. A row that declares no type
    and fills none of them cannot be routed at all.
    """
    df = data_processor.df
    if df.empty:
        return

    def problem(row) -> str:
        ligand_type = resolve_ligand_type(row)
        if ligand_type is None:
            # A row that names no ligand *at all* is a fold request, not a
            # malformed row: fold this target on its own. The distinction is
            # whether a ligand was named -- a row carrying a Ligand ID but no
            # description of it is still an error, because somebody meant to
            # supply one and it went missing.
            if not str(row.get(LIGAND_ID_COLUMN, "") or "").strip():
                return ""
            return (
                f"ligand {row.get(LIGAND_ID_COLUMN)!r} is named but not described: "
                "no Ligand Type and none of Ligand SMILES/Ligand CCD/"
                "Ligand InChI/Ligand Sequence is filled in"
            )
        needed = required_ligand_columns(ligand_type)
        if any(str(row.get(column, "") or "").strip() for column in needed):
            return ""
        return (
            f"Ligand Type '{ligand_type.value}' needs one of "
            f"{', '.join(needed)}, and none is filled in"
        )

    problems = df.apply(problem, axis=1)
    for (_, row), reason in zip(df.iterrows(), problems):
        if reason:
            data_processor.dropped_log.append(
                {"row": row.to_dict(), "column": "Ligand Type", "reason": reason}
            )
    data_processor.df = df[problems == ""].reset_index(drop=True)


def _drop_unparseable_smiles(data_processor: DataProcessor) -> None:
    """Rule 3, restricted to rows whose ligand really is a SMILES.

    An empty SMILES is not a bad SMILES -- for a CCD or macromolecular ligand
    there is simply nothing there to parse, and RDKit returns an empty
    molecule rather than None for "", which would read as valid anyway.
    """
    df = data_processor.df
    if df.empty:
        return

    def is_bad(row) -> bool:
        if resolve_ligand_type(row) is not LigandType.SMALL_MOLECULE:
            return False
        smiles = str(row.get(LIGAND_SMILES_COLUMN, "") or "").strip()
        return bool(smiles) and _is_invalid_smiles(smiles)

    mask = df.apply(is_bad, axis=1)
    for _, row in df[mask].iterrows():
        data_processor.dropped_log.append({
            "row": row.to_dict(),
            "column": LIGAND_SMILES_COLUMN,
            "reason": "ligand SMILES not parseable by RDKit",
        })
    data_processor.df = df[~mask].reset_index(drop=True)


def _drop_already_settled(data_processor: DataProcessor, run_ledger: RunLedger) -> None:
    """
    Rule 5 needs both DrugBank ID and UniProt ID together, but
    DataProcessor.drop_where only inspects one column at a time — so this
    rule is applied directly against the dataframe rather than through
    drop_where, while still logging to the same dropped_log for a single,
    unified filtered_out.csv.
    """
    df = data_processor.df
    mask = df.apply(
        lambda row: run_ledger.is_settled(row[LIGAND_ID_COLUMN], row[TARGET_ID_COLUMN]),
        axis=1,
    )
    for _, row in df[mask].iterrows():
        data_processor.dropped_log.append({
            "row": row.to_dict(),
            "column": f"{LIGAND_ID_COLUMN}+{TARGET_ID_COLUMN}",
            "reason": "pair already settled in run_ledger.csv from a previous run",
        })
    data_processor.df = df[~mask].reset_index(drop=True)


def write_filtered_out_report(data_processor: DataProcessor, out_path: Path) -> None:
    """Write data_processor.dropped_log to <run_dir>/filtered_out.csv."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[LIGAND_ID_COLUMN, TARGET_ID_COLUMN, "column", "reason"],
        )
        writer.writeheader()
        for entry in data_processor.dropped_log:
            row = entry["row"]
            writer.writerow({
                LIGAND_ID_COLUMN: row.get(LIGAND_ID_COLUMN, ""),
                TARGET_ID_COLUMN: row.get(TARGET_ID_COLUMN, ""),
                "column": entry["column"],
                "reason": entry["reason"],
            })
