"""
Concrete DrugBank-vs-UniProt filter rules, applied in Stage A before YAML
generation.

Every rejected row is logged with a reason via DataProcessor.drop_where, and
the log is written out as filtered_out.csv — replacing the old workflow's
approach of encoding a single rule in a filename (serag_errors_no_period.csv)
with a structured, multi-rule, auditable record.

Runtime/environment failures (GPU OOM, MSA server errors) are deliberately
NOT handled here — those are classified at retry time by
config.retry_policy, not rejected upfront, since they're not properties of
the input row.
"""

import csv
from pathlib import Path

from rdkit import Chem

from drugbank_pipeline.framework.data_processor import DataProcessor
from drugbank_pipeline.run_ledger import RunLedger
from drugbank_pipeline.schema import (
    DRUG_SMILES_COLUMN,
    DRUGBANK_ID_COLUMN,
    PROTEIN_SEQUENCE_COLUMN,
    REQUIRED_COLUMNS,
    UNIPROT_ID_COLUMN,
)


def _is_invalid_smiles(smiles) -> bool:
    if smiles is None or (isinstance(smiles, float)):  # NaN
        return True
    return Chem.MolFromSmiles(str(smiles)) is None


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
        PROTEIN_SEQUENCE_COLUMN,
        lambda seq: "." in str(seq),
        "protein sequence contains '.'",
    )

    data_processor.drop_where(
        PROTEIN_SEQUENCE_COLUMN,
        lambda seq: len(str(seq)) > max_protein_length,
        f"protein sequence longer than {max_protein_length} residues",
    )

    data_processor.drop_where(
        DRUG_SMILES_COLUMN,
        _is_invalid_smiles,
        "drug SMILES not parseable by RDKit",
    )

    # Rule 5 needs both DrugBank ID and UniProt ID together, which
    # drop_where (single-column) can't express directly — see
    # _drop_already_settled below.
    _drop_already_settled(data_processor, run_ledger)

    return data_processor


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
        lambda row: run_ledger.is_settled(row[DRUGBANK_ID_COLUMN], row[UNIPROT_ID_COLUMN]),
        axis=1,
    )
    for _, row in df[mask].iterrows():
        data_processor.dropped_log.append({
            "row": row.to_dict(),
            "column": f"{DRUGBANK_ID_COLUMN}+{UNIPROT_ID_COLUMN}",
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
            fieldnames=[DRUGBANK_ID_COLUMN, UNIPROT_ID_COLUMN, "column", "reason"],
        )
        writer.writeheader()
        for entry in data_processor.dropped_log:
            row = entry["row"]
            writer.writerow({
                DRUGBANK_ID_COLUMN: row.get(DRUGBANK_ID_COLUMN, ""),
                UNIPROT_ID_COLUMN: row.get(UNIPROT_ID_COLUMN, ""),
                "column": entry["column"],
                "reason": entry["reason"],
            })
