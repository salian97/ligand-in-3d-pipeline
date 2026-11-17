"""
Column name constants and case-id <-> (DrugBank ID, UniProt ID) parsing.

The 4 required columns match drugbank_pipeline.framework's own documented canonical
schema exactly (this project's data is in fact what that schema was modeled
on), so no column renaming is needed when passing this project's CSVs to
BoltzConfig.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

UNIPROT_ID_COLUMN = "UniProt ID"
PROTEIN_SEQUENCE_COLUMN = "Protein Sequence"
DRUGBANK_ID_COLUMN = "DrugBank ID"
DRUG_SMILES_COLUMN = "Drug SMILES"

REQUIRED_COLUMNS = [
    UNIPROT_ID_COLUMN,
    PROTEIN_SEQUENCE_COLUMN,
    DRUGBANK_ID_COLUMN,
    DRUG_SMILES_COLUMN,
]

# Case filename stem, e.g. "0009_DB00421_O00555" or "0009_DB00421_O00555_P"
# (pilot). DrugBank IDs are "DB" + digits; UniProt IDs are uppercase
# alphanumeric with occasional hyphens (isoform suffixes, e.g. "O00555-2").
_CASE_STEM_RE = re.compile(
    r"^(?P<file_number>\d+)_(?P<drugbank_id>DB\d+)_(?P<uniprot_id>[A-Z0-9][A-Z0-9\-]*?)(?P<pilot>_P)?$"
)


@dataclass(frozen=True)
class CaseId:
    file_number: str
    drugbank_id: str
    uniprot_id: str
    is_pilot: bool

    @property
    def pair(self) -> tuple:
        """The (DrugBank ID, UniProt ID) join key used throughout the pipeline."""
        return (self.drugbank_id, self.uniprot_id)


def parse_case_stem(stem: str) -> Optional[CaseId]:
    """
    Parse a YAML filename stem (no directory, no .yaml extension) back into
    its (DrugBank ID, UniProt ID) pair.

    Returns None if the stem doesn't match the expected naming convention,
    rather than raising — callers (e.g. Stage D's consolidation) should treat
    an unparseable case as its own reportable anomaly, not a crash.
    """
    match = _CASE_STEM_RE.match(stem)
    if not match:
        return None
    return CaseId(
        file_number=match.group("file_number"),
        drugbank_id=match.group("drugbank_id"),
        uniprot_id=match.group("uniprot_id"),
        is_pilot=match.group("pilot") is not None,
    )


def pairs_in_subdir(yaml_root: Path, subdir: str) -> Iterator[CaseId]:
    """Parse every YAML filename in <yaml_root>/<subdir> back into a CaseId.
    Used wherever a whole subdirectory (one META-Farm batch case) needs to
    be attributed back to its underlying (DrugBank ID, UniProt ID) pairs —
    e.g. reporting every pair in a permanently-failed or MSA-excluded
    subdirectory in the final QA report."""
    subdir_path = Path(yaml_root) / subdir
    if not subdir_path.is_dir():
        return
    for yaml_file in subdir_path.glob("*.yaml"):
        case_id = parse_case_stem(yaml_file.stem)
        if case_id is not None:
            yield case_id


def pair_key(drugbank_id: str, uniprot_id: str) -> str:
    """Stable string key for a (DrugBank ID, UniProt ID) pair, used as the
    row key in run_ledger.csv / uploaded_registry.csv."""
    return f"{drugbank_id}_{uniprot_id}"
