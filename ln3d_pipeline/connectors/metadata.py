"""
Cross-check a ligand's declared metadata against PubChem (paper section 2.2).

Section 2.2 describes validating input records against public chemistry
databases. This does that for the ligand half: given a row's InChIKey, ask
PubChem what it holds for that compound and compare, field by field, against
what the input claims.

**It reports disagreement; it never corrects it.** A formula that differs
from PubChem's is a fact about your database, and what to do about it is a
curation decision belonging to whoever maintains that database. Silently
replacing a value would also make the pipeline's output untraceable to its
input, which is the opposite of what section 2.2 is for.

The comparisons are deliberately not all equal-or-not, because the fields
behave differently:

* **Formula** -- exact string match. Both sources use Hill notation, so a
  difference is a real difference.
* **Molecular weight** -- numeric, within a tolerance. Sources round
  differently, and more importantly they may describe different *forms*: a
  salt against its free base differs by tens of daltons. The tolerance is
  tight enough that such a difference is reported rather than absorbed.
* **InChI** -- exact match, since it is a canonical string by construction.
* **SMILES** -- compared only after both sides are canonicalised by RDKit.
  Two toolkits write the same molecule differently, so a literal comparison
  would report disagreement on almost every row and teach people to ignore
  the output. Without RDKit the check is skipped and says so.

Like the structure sources, this needs internet and so belongs on a login
node. It is opt-in (`ln3dp-check --online`) because it costs one request per
distinct compound, and the structural checks it supplements cost nothing.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional

from ln3d_pipeline.connectors.base import (
    Availability,
    Connector,
    ExecutionEnvironment,
    module_is_importable,
)
from ln3d_pipeline.connectors.structures import HttpClient, StructureUnavailable
from ln3d_pipeline.schema import (
    LIGAND_FORMULA_COLUMN,
    LIGAND_INCHI_COLUMN,
    LIGAND_INCHIKEY_COLUMN,
    LIGAND_MW_COLUMN,
    LIGAND_SMILES_COLUMN,
)

#: Daltons. Loose enough to absorb rounding between sources, tight enough
#: that a salt reported against its free base is flagged rather than hidden.
MW_TOLERANCE = 0.5

#: What a check can conclude. `unavailable` is kept distinct from `agrees`
#: so that "we could not look" never reads as "we looked and it was fine".
AGREES = "agrees"
DIFFERS = "differs"
NOT_CLAIMED = "not_claimed"
UNAVAILABLE = "unavailable"
SKIPPED = "skipped"


@dataclass(frozen=True)
class FieldCheck:
    field: str
    verdict: str
    claimed: str = ""
    authoritative: str = ""
    note: str = ""

    @property
    def is_problem(self) -> bool:
        return self.verdict == DIFFERS


def _canonical_smiles(smiles: str) -> Optional[str]:
    """RDKit's canonical form, or None if RDKit cannot read it."""
    try:
        from rdkit import Chem
        from rdkit import RDLogger
    except ImportError:
        return None

    RDLogger.DisableLog("rdApp.*")
    molecule = Chem.MolFromSmiles(str(smiles))
    return Chem.MolToSmiles(molecule) if molecule is not None else None


class PubChemSource(Connector):
    """Authoritative small-molecule properties, by InChIKey."""

    name = "pubchem"
    role = "Ligand metadata cross-check (PubChem)"
    paper_section = "2.2"
    ligand_types = ("small_molecule",)
    environment = ExecutionEnvironment.IN_PROCESS

    PROPERTY_URL = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/inchikey/{key}"
        "/property/MolecularFormula,MolecularWeight,InChI,InChIKey,SMILES/JSON"
    )

    def __init__(self, http: Optional[HttpClient] = None):
        self.http = http or HttpClient()
        self._cache: Dict[str, Optional[dict]] = {}

    def properties(self, inchikey: str) -> Optional[dict]:
        """PubChem's record for this InChIKey, or None.

        Cached per instance: a database carries the same compound against
        many targets -- the historical DrugBank run has 18,932 pairs built
        from 2,171 distinct ligands -- and asking a public service the same
        question nine times over would be slow and rude in equal measure.
        """
        key = (inchikey or "").strip().upper()
        if not key:
            return None
        if key in self._cache:
            return self._cache[key]

        try:
            payload = self.http.get_json(self.PROPERTY_URL.format(key=key))
            records = (payload or {}).get("PropertyTable", {}).get("Properties", [])
            found = records[0] if records else None
        except (StructureUnavailable, RuntimeError):
            # An unknown InChIKey answers 404. A transport failure looks the
            # same from here, and both mean the same thing for a check that
            # is advisory: nothing to compare against.
            found = None

        self._cache[key] = found
        return found

    def check_row(self, row: dict) -> List[FieldCheck]:
        """Compare one input row's declared chemistry against PubChem.

        An empty list means there was no InChIKey to look up -- the check
        needs one, and guessing a compound from its name is how the wrong
        molecule gets validated as correct.
        """
        inchikey = str(row.get(LIGAND_INCHIKEY_COLUMN, "") or "").strip()
        if not inchikey:
            return []

        record = self.properties(inchikey)
        if record is None:
            return [FieldCheck(LIGAND_INCHIKEY_COLUMN, UNAVAILABLE, claimed=inchikey,
                               note="PubChem has no record for this InChIKey")]

        return [
            self._check_formula(row, record),
            self._check_weight(row, record),
            self._check_exact(row, record, LIGAND_INCHI_COLUMN, "InChI"),
            self._check_smiles(row, record),
        ]

    # -- individual comparisons -------------------------------------------

    @staticmethod
    def _claimed(row: dict, column: str) -> str:
        return str(row.get(column, "") or "").strip()

    def _check_formula(self, row, record) -> FieldCheck:
        claimed = self._claimed(row, LIGAND_FORMULA_COLUMN)
        theirs = str(record.get("MolecularFormula", "") or "")
        if not claimed:
            return FieldCheck(LIGAND_FORMULA_COLUMN, NOT_CLAIMED, authoritative=theirs)
        verdict = AGREES if claimed.replace(" ", "") == theirs.replace(" ", "") else DIFFERS
        return FieldCheck(LIGAND_FORMULA_COLUMN, verdict, claimed, theirs)

    def _check_weight(self, row, record) -> FieldCheck:
        claimed = self._claimed(row, LIGAND_MW_COLUMN)
        # PubChem sends molecular weight as a *string*, not a number.
        theirs = str(record.get("MolecularWeight", "") or "")
        if not claimed:
            return FieldCheck(LIGAND_MW_COLUMN, NOT_CLAIMED, authoritative=theirs)
        try:
            difference = abs(float(claimed) - float(theirs))
        except (TypeError, ValueError):
            return FieldCheck(LIGAND_MW_COLUMN, SKIPPED, claimed, theirs,
                              note="not a number on one side")
        verdict = AGREES if difference <= MW_TOLERANCE else DIFFERS
        note = "" if verdict == AGREES else (
            f"differs by {difference:.2f} Da -- often a salt form against a free base"
        )
        return FieldCheck(LIGAND_MW_COLUMN, verdict, claimed, theirs, note)

    def _check_exact(self, row, record, column, key) -> FieldCheck:
        claimed = self._claimed(row, column)
        theirs = str(record.get(key, "") or "")
        if not claimed:
            return FieldCheck(column, NOT_CLAIMED, authoritative=theirs)
        verdict = AGREES if claimed == theirs else DIFFERS
        return FieldCheck(column, verdict, claimed, theirs)

    def _check_smiles(self, row, record) -> FieldCheck:
        claimed = self._claimed(row, LIGAND_SMILES_COLUMN)
        theirs = str(record.get("SMILES", "") or "")
        if not claimed:
            return FieldCheck(LIGAND_SMILES_COLUMN, NOT_CLAIMED, authoritative=theirs)

        ours_canonical = _canonical_smiles(claimed)
        theirs_canonical = _canonical_smiles(theirs)
        if ours_canonical is None or theirs_canonical is None:
            # Either RDKit is absent, or one side is unreadable. Both mean
            # the comparison cannot be made; a literal string comparison
            # would report disagreement on nearly every row, because two
            # toolkits write the same molecule differently.
            return FieldCheck(
                LIGAND_SMILES_COLUMN, SKIPPED, claimed, theirs,
                note="needs RDKit to canonicalise both sides before comparing",
            )
        verdict = AGREES if ours_canonical == theirs_canonical else DIFFERS
        return FieldCheck(LIGAND_SMILES_COLUMN, verdict, claimed, theirs)

    def availability(self) -> Availability:
        ok = module_is_importable("requests")
        return Availability(
            name=self.name,
            installed=ok,
            version="web API" if ok else None,
            detail=f"{self.role}; needs internet (login node, not a compute node)",
            remedy="pip install requests   # a core dependency; should already be present",
        )


def check_frame(frame, pubchem: Optional[PubChemSource] = None,
                limit: Optional[int] = None) -> Dict[str, List[FieldCheck]]:
    """Cross-check every distinct compound in a frame.

    Keyed by InChIKey rather than by row, because the work is per compound:
    checking the same molecule once for each target it appears against would
    multiply the requests without adding an answer.
    """
    source = pubchem or PubChemSource()
    findings: Dict[str, List[FieldCheck]] = {}

    for row in frame.to_dict("records"):
        inchikey = str(row.get(LIGAND_INCHIKEY_COLUMN, "") or "").strip()
        if not inchikey or inchikey in findings:
            continue
        findings[inchikey] = source.check_row(row)
        if limit is not None and len(findings) >= limit:
            break
    return findings
