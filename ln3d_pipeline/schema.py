"""
The canonical input schema: column names, ligand-type routing, and
case-id <-> (ligand, target) parsing.

One input row describes one ligand paired with one target. The pipeline is
database-neutral, so the headings name the roles rather than any particular
source: `Ligand ID` and `Target ID`, not `DrugBank ID` and `UniProt ID`.

Headings are matched case-insensitively and ignoring spaces, underscores
and hyphens, so `Ligand ID`, `ligand_id` and `LIGAND-ID` are all the same
column. That matters because JSON and XML cannot comfortably carry spaces
in keys, and the pipeline accepts both. The legacy DrugBank headings are
accepted as aliases too, so files written for the earlier DrugBank-specific
pipeline keep working unchanged.
"""

import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, Iterable, Iterator, Optional, List

# --- Canonical column names ---
LIGAND_ID_COLUMN = "Ligand ID"
LIGAND_NAME_COLUMN = "Ligand Name"
LIGAND_TYPE_COLUMN = "Ligand Type"
LIGAND_SMILES_COLUMN = "Ligand SMILES"
LIGAND_SEQUENCE_COLUMN = "Ligand Sequence"
LIGAND_CCD_COLUMN = "Ligand CCD"
LIGAND_INCHI_COLUMN = "Ligand InChI"
LIGAND_INCHIKEY_COLUMN = "Ligand InChIKey"
LIGAND_MW_COLUMN = "Ligand Molecular Weight"
LIGAND_FORMULA_COLUMN = "Ligand Molecular Formula"
TARGET_ID_COLUMN = "Target ID"
TARGET_SEQUENCE_COLUMN = "Target Sequence"

#: Optional, and the only column that selects a *tool* rather than describing
#: the data. Left empty -- which is the normal case -- the backend follows
#: from the ligand type, as it always has. Naming one overrides that, which
#: matters because more than one backend can model the same ligand type:
#: a protein complex can go to Boltz-2 or to AlphaFold2, and which one is a
#: scientific choice the input should be able to express.
PREDICTION_BACKEND_COLUMN = "Prediction Backend"

#: Optional interface knowledge, for antibody cases docked with HADDOCK3.
#: Both are residue selections like ``"31-35,50,52-56"``; see
#: ``connectors.paratope.parse_residue_selection``.
#:
#: `Paratope Residues` is the **highest-precedence** paratope source: a row
#: that fills it never invokes a predictor. That ordering is deliberate --
#: a curator who has read the structure knows more than ProABC-2 does.
#:
#: `Epitope Residues` matters more than it looks. HADDOCK3 is *information-
#: driven* docking, and with no epitope the antigen's whole accessible
#: surface goes in as passive restraints -- BonvinLab's "All Surface"
#: scenario, which scores 7.5% top-1 against 32.5% for the same complexes
#: with a known epitope. Before this column there was no way for an input to
#: carry an epitope even when the curator knew it, so every antibody case
#: silently took the weak path.
#: Optional paths to *already solved or already predicted* structures for
#: either partner. Highest precedence of all structure sources: a path given
#: here is used as-is and nothing is retrieved or folded for that partner.
#:
#: These exist because HADDOCK3 docks coordinates, not sequences, and the
#: input table otherwise carries only sequences. They are not antibody-only:
#: a user-supplied structure is useful for any ligand type.
LIGAND_STRUCTURE_COLUMN = "Ligand Structure"
TARGET_STRUCTURE_COLUMN = "Target Structure"

PARATOPE_COLUMN = "Paratope Residues"
EPITOPE_COLUMN = "Epitope Residues"

#: Chemically modified residues, as `position:CCD` items -- `"3:OMU"`, or
#: `"1-5:UPS, 10:A2M"`. Chains are separated by the same `|` that separates
#: them in the sequence column, so the third group modifies the third chain.
#:
#: These matter far more for nucleic acids than the column count suggests.
#: Approved antisense and siRNA drugs are almost never plain RNA: they carry
#: 2'-O-methyl sugars, locked bridges and phosphorothioate backbones, and
#: those modifications are most of what makes them drugs. Without this column
#: every such drug was folded as though it were unmodified -- not a rougher
#: model of the drug, a model of a different molecule. Boltz has always
#: accepted them; the pipeline simply never said so.
#:
#: Protein rows may use them too (a phosphoserine is the same mechanism),
#: which is why the names are not nucleic-acid specific.
LIGAND_MODIFICATIONS_COLUMN = "Ligand Modifications"
TARGET_MODIFICATIONS_COLUMN = "Target Modifications"

# Every row needs a ligand, a target, and enough to identify both. What
# counts as "enough" for the ligand depends on its type -- see
# required_ligand_columns.
REQUIRED_COLUMNS = [
    LIGAND_ID_COLUMN,
    TARGET_ID_COLUMN,
    TARGET_SEQUENCE_COLUMN,
]

#: What every *row* must actually fill in, as opposed to what the table must
#: have a column for. The two differ for exactly one reason: a row may
#: legitimately have **no ligand at all** -- folding one partner on its own,
#: which is both an apo request and how a docking case gets coordinates.
#:
#: `Ligand ID` stays in REQUIRED_COLUMNS so a table missing the column
#: entirely is still rejected up front, which catches a genuinely wrong file
#: rather than letting every row fail one at a time.
ROW_REQUIRED_COLUMNS = [
    TARGET_ID_COLUMN,
    TARGET_SEQUENCE_COLUMN,
]


class LigandType(str, Enum):
    """How a ligand should be modelled, which decides its route through the
    pipeline and how its Boltz-2 input is written."""

    SMALL_MOLECULE = "small_molecule"
    PROTEIN = "protein"
    ANTIBODY = "antibody"
    DNA = "dna"
    RNA = "rna"


#: The ligand representation each type needs; a row must fill at least one.
LIGAND_REPRESENTATION_COLUMNS: Dict[LigandType, tuple] = {
    LigandType.SMALL_MOLECULE: (LIGAND_SMILES_COLUMN, LIGAND_CCD_COLUMN, LIGAND_INCHI_COLUMN),
    LigandType.PROTEIN: (LIGAND_SEQUENCE_COLUMN,),
    LigandType.ANTIBODY: (LIGAND_SEQUENCE_COLUMN,),
    LigandType.DNA: (LIGAND_SEQUENCE_COLUMN,),
    LigandType.RNA: (LIGAND_SEQUENCE_COLUMN,),
}


def fold_heading(name: str) -> str:
    """Fold a heading to its comparison form: lowercase, alphanumeric only."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


CANONICAL_COLUMNS = [
    LIGAND_ID_COLUMN, LIGAND_NAME_COLUMN, LIGAND_TYPE_COLUMN, LIGAND_SMILES_COLUMN,
    LIGAND_SEQUENCE_COLUMN, LIGAND_CCD_COLUMN, LIGAND_INCHI_COLUMN, LIGAND_INCHIKEY_COLUMN,
    LIGAND_MW_COLUMN, LIGAND_FORMULA_COLUMN, TARGET_ID_COLUMN, TARGET_SEQUENCE_COLUMN,
    PREDICTION_BACKEND_COLUMN, PARATOPE_COLUMN, EPITOPE_COLUMN,
    LIGAND_STRUCTURE_COLUMN, TARGET_STRUCTURE_COLUMN,
    LIGAND_MODIFICATIONS_COLUMN, TARGET_MODIFICATIONS_COLUMN,
]

#: Folded heading -> canonical heading. Includes each canonical name itself,
#: the DrugBank-era names this pipeline used before it was generalised, and
#: the obvious synonyms a curator might reach for.
COLUMN_ALIASES: Dict[str, str] = {fold_heading(c): c for c in CANONICAL_COLUMNS}
COLUMN_ALIASES.update({
    fold_heading(alias): canonical
    for alias, canonical in {
        # Legacy DrugBank-specific headings.
        "DrugBank ID": LIGAND_ID_COLUMN,
        "Drug SMILES": LIGAND_SMILES_COLUMN,
        "Drug Name": LIGAND_NAME_COLUMN,
        "UniProt ID": TARGET_ID_COLUMN,
        "Protein Sequence": TARGET_SEQUENCE_COLUMN,
        # What a curator would plausibly head the backend column.
        "Backend": PREDICTION_BACKEND_COLUMN,
        "Predictor": PREDICTION_BACKEND_COLUMN,
        "Prediction Tool": PREDICTION_BACKEND_COLUMN,
        # Synonyms from other sources.
        "GenBank ID": TARGET_ID_COLUMN,
        "SMILES": LIGAND_SMILES_COLUMN,
        "InChI": LIGAND_INCHI_COLUMN,
        "InChIKey": LIGAND_INCHIKEY_COLUMN,
        "Molecular Weight": LIGAND_MW_COLUMN,
        "Molecular Formula": LIGAND_FORMULA_COLUMN,
        "CCD": LIGAND_CCD_COLUMN,
        # Interface knowledge. "Binding Site" is deliberately NOT aliased to
        # either: it is used for both sides in the literature, and guessing
        # wrong would drive the docking at the wrong molecule.
        "Paratope": PARATOPE_COLUMN,
        "Antibody Residues": PARATOPE_COLUMN,
        "Epitope": EPITOPE_COLUMN,
        "Antigen Residues": EPITOPE_COLUMN,
        "Antibody Structure": LIGAND_STRUCTURE_COLUMN,
        "Ligand PDB": LIGAND_STRUCTURE_COLUMN,
        "Antigen Structure": TARGET_STRUCTURE_COLUMN,
        "Target PDB": TARGET_STRUCTURE_COLUMN,
        # Modified residues. "Modifications" alone is deliberately NOT
        # aliased: like "Binding Site", it names neither side, and putting a
        # drug's chemistry on its target would model both molecules wrongly.
        "Ligand Modified Residues": LIGAND_MODIFICATIONS_COLUMN,
        "Drug Modifications": LIGAND_MODIFICATIONS_COLUMN,
        "Target Modified Residues": TARGET_MODIFICATIONS_COLUMN,
        "Protein Modifications": TARGET_MODIFICATIONS_COLUMN,
    }.items()
})


def canonical_heading(name: str) -> Optional[str]:
    """The canonical form of one input heading, or None if unrecognised.

    Unrecognised headings are not an error: a source database carries its own
    extra metadata, which the pipeline passes through to the results untouched.
    """
    return COLUMN_ALIASES.get(fold_heading(name))


def canonicalize_headings(names: Iterable[str]) -> Dict[str, str]:
    """{original heading: canonical heading} for the headings we recognise.

    Raises ValueError if two headings fold to the same canonical name.

    Folding is deliberately forgiving -- `Ligand ID`, `ligand_id` and
    `Ligand-ID` all mean the same column, which is what lets someone else's
    database be read without editing it first. The cost is that one file can
    carry two headings that fold together, and renaming both leaves a frame
    with two columns of the same name. pandas allows that, so nothing fails
    at the time; `frame["Ligand ID"]` then quietly stops being a column and
    becomes a two-column frame, and which value survives depends on which
    code reaches it first.

    There is no defensible way to choose between them, so this does not try.
    The caller turns this into an error naming the file.
    """
    mapping: Dict[str, str] = {}
    claimed: Dict[str, List[str]] = {}
    for name in names:
        canonical = canonical_heading(name)
        if canonical is None:
            continue
        mapping[name] = canonical
        claimed.setdefault(canonical, []).append(name)

    collisions = {c: originals for c, originals in claimed.items()
                  if len(originals) > 1}
    if collisions:
        detail = "; ".join(
            f"{', '.join(repr(o) for o in originals)} all mean {canonical!r}"
            for canonical, originals in sorted(collisions.items())
        )
        raise ValueError(
            f"two or more headings mean the same column: {detail}. "
            f"Keep one of each and remove or rename the others -- which value "
            f"was meant cannot be guessed from the file."
        )
    return mapping


def _looks_like_nucleic_acid(sequence: str) -> Optional[LigandType]:
    """DNA/RNA if the sequence uses only nucleotide letters, else None.

    Deliberately strict: a short protein sequence of alanine, cysteine,
    glycine and threonine would otherwise be mistaken for DNA, so a sequence
    must be long enough for the coincidence to be implausible.

    The chains are joined before the alphabet is checked. A multi-chain
    sequence carries CHAIN_SEPARATOR between its chains -- double-stranded
    DNA is the ordinary case, not an exotic one -- and the separator is not a
    nucleotide letter, so testing the raw string failed on every nucleic acid
    with more than one chain and let it fall through to protein. Nothing
    reported that, because inference has no way to be unsure; it just returns
    the fallback.

    The length rule applies to the chains together. It is about how much
    evidence there is in total, not how it happens to be divided up, so two
    chains of eight bases satisfy it exactly as one of sixteen does.

    Letters are pooled across chains rather than decided per chain, which
    gives a hybrid the right answer for free: DNA beside RNA yields
    {A,C,G,T,U}, a subset of neither alphabet, so nothing is inferred and the
    molecule has to be declared instead of guessed at.
    """
    chains = [c.strip() for c in str(sequence).split(CHAIN_SEPARATOR)]
    joined = "".join(c for c in chains if c)
    if len(joined) < 12:
        return None
    letters = set(joined.upper())
    if letters <= set("ACGTN"):
        return LigandType.DNA
    if letters <= set("ACGUN"):
        return LigandType.RNA
    return None


def infer_ligand_type(row: dict) -> LigandType:
    """
    Decide how to model a row's ligand.

    An explicit `Ligand Type` always wins; inference only fills the gap when
    the column is absent or blank, so a curator can always override it.

    Inference reads which representation the row actually carries: a SMILES,
    InChI or CCD code means a small molecule, and a sequence means a
    macromolecule, with DNA and RNA told apart from protein by their
    alphabet. What inference cannot do is recognise an antibody -- an
    antibody and an ordinary protein drug look identical here, yet they route
    to different tools -- so antibodies must say so explicitly.
    """
    declared = str(row.get(LIGAND_TYPE_COLUMN, "") or "").strip()
    if declared:
        folded = fold_heading(declared)
        for ligand_type in LigandType:
            if fold_heading(ligand_type.value) == folded:
                return ligand_type
        raise ValueError(
            f"Unknown {LIGAND_TYPE_COLUMN} {declared!r}. "
            f"Expected one of: {', '.join(t.value for t in LigandType)}."
        )

    for column in (LIGAND_SMILES_COLUMN, LIGAND_CCD_COLUMN, LIGAND_INCHI_COLUMN):
        if str(row.get(column, "") or "").strip():
            return LigandType.SMALL_MOLECULE

    sequence = str(row.get(LIGAND_SEQUENCE_COLUMN, "") or "").strip()
    if sequence:
        return _looks_like_nucleic_acid(sequence) or LigandType.PROTEIN

    raise ValueError(
        f"Cannot tell what kind of ligand this row describes: it has no "
        f"{LIGAND_TYPE_COLUMN}, and none of "
        f"{LIGAND_SMILES_COLUMN}/{LIGAND_CCD_COLUMN}/{LIGAND_INCHI_COLUMN}/"
        f"{LIGAND_SEQUENCE_COLUMN} is filled in."
    )


def resolve_ligand_type(row: dict) -> Optional[LigandType]:
    """infer_ligand_type, but None instead of an exception when the row does
    not say and cannot be read.

    Stage A uses this to fill the column in for every row it can, so the
    resolved type is visible in the run's input.csv. A row it cannot resolve
    is a filtering decision -- it gets dropped with a reason -- rather than
    something that should stop the whole run.
    """
    try:
        return infer_ligand_type(row)
    except ValueError:
        return None


#: Separator for a sequence cell that holds several chains, such as an
#: antibody's heavy and light. `DataProcessorConfig.chain_separator` defaults
#: to this; it is defined here because routing now depends on the chain count,
#: and the two must not drift apart.
CHAIN_SEPARATOR = "|"

#: How an antibody is built. Derived, never declared -- see `antibody_format`.
ANTIBODY_SINGLE_DOMAIN = "single_domain"
ANTIBODY_CONVENTIONAL = "conventional"


def sequence_chains(value) -> list:
    """The chains in one sequence cell. A single sequence is the normal case."""
    if value is None or (isinstance(value, float) and value != value):
        return []
    parts = str(value).split(CHAIN_SEPARATOR)
    return [part.strip() for part in parts if part.strip()]


def cell_text(value) -> str:
    """One input cell as stripped text, with every flavour of empty as "".

    pandas hands back the float NaN for an empty cell unless it is told
    otherwise. `str(nan)` is "nan", and `nan or ""` keeps the nan because a
    float NaN is truthy -- so a parser that writes `str(value or "")` reads an
    empty cell as the literal text "nan" and then refuses it as malformed.

    The file loaders pass `keep_default_na=False`, so a CSV or spreadsheet
    cannot produce one; a frame built anywhere else can.
    """
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return str(value).strip()


def parse_residue_selection(value) -> list:
    """Residue numbers from an input cell: `"31-35, 50, 52-56"` -> [31,...].

    Accepts commas, semicolons or whitespace as separators and `a-b` ranges,
    because a curator copying from a paper, a PyMOL selection or a spreadsheet
    will produce all three. Returns a sorted, de-duplicated list.

    Raises ValueError on anything it cannot read, rather than skipping it. A
    silently dropped residue is a differently-docked complex, not a smaller
    one -- the restraints are the whole point of using HADDOCK3 at all.
    """
    text = cell_text(value)
    if not text:
        return []
    residues = set()
    for token in re.split(r"[,;\s]+", text):
        if not token:
            continue
        match = re.fullmatch(r"(-?\d+)\s*-\s*(-?\d+)", token)
        if match:
            low, high = int(match.group(1)), int(match.group(2))
            if low > high:
                raise ValueError(
                    f"residue range {token!r} runs backwards; expected low-high"
                )
            residues.update(range(low, high + 1))
            continue
        if re.fullmatch(r"-?\d+", token):
            residues.add(int(token))
            continue
        raise ValueError(
            f"cannot read {token!r} as a residue number or range in {text!r}"
        )
    return sorted(residues)


def parse_modifications(value) -> list:
    """Modified residues from one chain's cell: `"1-5:UPS, 10:A2M"` ->
    [(1,'UPS'), ..., (5,'UPS'), (10,'A2M')].

    A range exists because real oligonucleotide drugs are modified in runs,
    not at single positions: a phosphorothioate gapmer carries PS across most
    of its backbone, and `"1-19:UPS"` is what a curator would otherwise have
    to write nineteen times.

    Separators inside a chain are commas, semicolons or whitespace. The `|`
    that separates chains is deliberately not one of them -- the caller
    splits on that first, so that a cell describing a two-chain siRNA cannot
    silently collapse into one chain's worth of modifications.

    Raises ValueError on anything it cannot read, like
    `parse_residue_selection` and for the same reason: a silently dropped
    modification is a different molecule, not a simpler one. Whether the code
    names a component that exists is checked later, where Boltz's component
    cache is available -- see `ln3d_pipeline.check`.
    """
    text = cell_text(value)
    if not text:
        return []
    out = []
    for token in re.split(r"[,;\s]+", text):
        if not token:
            continue
        match = re.fullmatch(r"(\d+)(?:\s*-\s*(\d+))?\s*:\s*([A-Za-z0-9]{1,5})", token)
        if not match:
            raise ValueError(
                f"cannot read {token!r} as a modification in {text!r}; expected "
                f"position:CCD such as 3:OMU, or a range such as 1-5:UPS"
            )
        low = int(match.group(1))
        high = int(match.group(2)) if match.group(2) else low
        code = match.group(3).upper()
        if high < low:
            raise ValueError(
                f"modification range {token!r} runs backwards; expected low-high")
        out.extend((position, code) for position in range(low, high + 1))
    return out


def modifications_by_chain(value, separator: str = "|") -> list:
    """One list of modifications per chain, in the order the chains appear.

    The cell is split on the same separator as the sequence column, so a
    two-chain siRNA writes `"1-19:UPS | 1-19:UPS"`. A cell naming no chain
    separator modifies the first chain, which is every single-chain case.
    """
    text = cell_text(value)
    if not text:
        return []
    groups = text.split(separator) if separator else [text]
    return [parse_modifications(group) for group in groups]


def epitope_residues(row: dict) -> list:
    """The antigen residues this row declares, or []."""
    return parse_residue_selection(row.get(EPITOPE_COLUMN, ""))


def paratope_residues(row: dict) -> list:
    """The antibody residues this row declares, or []."""
    return parse_residue_selection(row.get(PARATOPE_COLUMN, ""))


def epitope_known(row: dict) -> bool:
    """Whether the input tells us where on the antigen to dock.

    This is a *routing* input, not a detail: it decides whether an antibody
    row goes to HADDOCK3 or to Boltz-2. HADDOCK3 scores 0.66 top-1 with a
    true epitope and 0.075 without, against roughly 0.38 for modern
    co-folding, so a row that cannot say where the interface is belongs on
    the co-folding path. See `connectors.ANTIBODY_ROUTES`.

    Unreadable text counts as "not known" rather than raising, because this
    is asked while deciding where a row goes, and refusing to route a row is
    a worse answer than routing it to the method that needs no epitope. The
    parse error still surfaces: `ln3dp-check` validates the column directly
    and reports it against the offending rows.
    """
    try:
        return bool(epitope_residues(row))
    except ValueError:
        return False


def antibody_format(row: dict) -> str:
    """Whether an antibody row is single-domain or conventional, or "".

    Returns "" for any row that is not an antibody, so a caller can pass the
    result straight to `resolve_backend` without branching.

    **Why this exists, and why it keys on chain count.** Single-domain
    antibodies -- camelid VHH, nanobodies, VNAR, humanised VHH, human dAbs --
    go to Boltz-2, while conventional antibodies go to HADDOCK3. The trigger
    is the chain count rather than any test for "is this a VHH", because what
    actually breaks is ProABC-2's requirement for a light-chain FASTA, and
    that is a chain-count property. Routing on it catches every single-domain
    class identically, which a hallmark test would not: the Kabat 37/44/45/47
    tetrad leaks in both directions, and a humanised VHH loses the signature
    by construction, which is why OPIG uses a random forest for it rather
    than a rule.

    **And why single-domain goes to Boltz-2 is not because it is easier.**
    It is harder -- AlphaFold3 scores 38.1% on conventional antibodies
    against 31.4% on nanobodies, and CDR-H3 accuracy degrades without the
    light chain. The decision rests on HADDOCK3 being weak in the regime this
    pipeline actually runs it: with no epitope known, BonvinLab's own
    "All Surface" scenario scores 7.5% top-1 against AlphaFold-type methods'
    32.5% on the same complexes, and HADDOCK's developers advise preferring
    the latter when no epitope is available.

    Precedent for splitting on exactly this: ImmuneBuilder ships two models
    on the same line, `ABodyBuilder2` for paired sequences and
    `NanoBodyBuilder2` for a single heavy chain.
    """
    declared = str(row.get(LIGAND_TYPE_COLUMN, "") or "").strip()
    if not declared or fold_heading(declared) != fold_heading(LigandType.ANTIBODY.value):
        return ""
    chains = sequence_chains(row.get(LIGAND_SEQUENCE_COLUMN, ""))
    return ANTIBODY_SINGLE_DOMAIN if len(chains) == 1 else ANTIBODY_CONVENTIONAL


def required_ligand_columns(ligand_type: LigandType) -> tuple:
    """The representation columns a row of this type must fill at least one of."""
    return LIGAND_REPRESENTATION_COLUMNS[ligand_type]


# Case filename stem, e.g. "0009_DB00421_O00555" or "0009_DB00421_O00555_P"
# (pilot). Identifiers may not contain underscores, since the stem uses them
# as its field separator -- the input parser rejects such ids rather than
# writing filenames that cannot be read back.
#: `<n>_<ligand>_<target>[_P]`, where the ligand slot may be **empty** --
#: `<n>__<target>` -- for a case with no ligand: folding one partner on its
#: own, which is how HADDOCK3 gets coordinates and what an apo fold request
#: is.
#:
#: The empty slot is kept rather than dropped to two fields, and the reason
#: is not cosmetic. `_P` marks the first case in every chunk, so it is
#: common rather than rare, and a two-field `0_P00001_P` reads equally well
#: as *(file 0, ligand P00001, pilot)* and *(file 0, target P00001, pilot)*.
#: Three fields with one empty cannot be ambiguous, because `ID_FORBIDDEN_RE`
#: already forbids `_` inside an identifier. The double underscore also reads
#: as "no ligand" at a glance and sorts correctly in `ls`.
_CASE_STEM_RE = re.compile(
    r"^(?P<file_number>\d+)"
    r"_(?P<ligand_id>[A-Za-z0-9][A-Za-z0-9.\-]*)?"
    r"_(?P<target_id>[A-Za-z0-9][A-Za-z0-9.\-]*?)"
    r"(?P<pilot>_P)?$"
)

#: Characters that would make an identifier unreadable in a case filename.
ID_FORBIDDEN_RE = re.compile(r"[^A-Za-z0-9.\-]")


@dataclass(frozen=True)
class CaseId:
    #: None -- not "" -- when the case has no ligand. The distinction is
    #: load-bearing: `.pair` still returns a 2-tuple so the ledger's
    #: two-column key and every downstream consumer are unchanged, while
    #: `ligand_id is None` lets code that cares tell "no ligand" from "a
    #: ligand whose id happens to be empty" without string comparisons.
    file_number: str
    ligand_id: Optional[str]
    target_id: str
    is_pilot: bool

    @property
    def pair(self) -> tuple:
        """The (Ligand ID, Target ID) join key used throughout the pipeline."""
        return (self.ligand_id or "", self.target_id)

    @property
    def is_apo(self) -> bool:
        """Whether this case folds one partner with nothing bound to it."""
        return self.ligand_id is None


def parse_case_stem(stem: str) -> Optional[CaseId]:
    """
    Parse a YAML filename stem (no directory, no .yaml extension) back into
    its (Ligand ID, Target ID) pair.

    Returns None if the stem doesn't match the expected naming convention,
    rather than raising — callers (e.g. Stage D's consolidation) should treat
    an unparseable case as its own reportable anomaly, not a crash.
    """
    match = _CASE_STEM_RE.match(stem)
    if not match:
        return None
    return CaseId(
        file_number=match.group("file_number"),
        ligand_id=match.group("ligand_id"),
        target_id=match.group("target_id"),
        is_pilot=match.group("pilot") is not None,
    )


def pairs_in_subdir(yaml_root: Path, subdir: str) -> Iterator[CaseId]:
    """Parse every YAML filename in <yaml_root>/<subdir> back into a CaseId.
    Used wherever a whole subdirectory (one META-Farm batch case) needs to
    be attributed back to its underlying (Ligand ID, Target ID) pairs —
    e.g. reporting every pair in a permanently-failed or MSA-excluded
    subdirectory in the final QA report.

    A run started with --materialize-inputs has no YAMLs here: each batch
    builds its own on the compute node at run time. Listing the directory
    would then yield nothing, and every pair in an MSA-excluded or
    permanently failed batch would reach the QA report as UNRESOLVED instead
    of with its real status. So when the directory holds no YAMLs, the
    batch's cases are read from case_manifest.csv, which Stage A writes
    beside `yamls/` -- the same fallback orchestrate.pending_yamls makes. A
    run with no manifest predates it, and keeps the old empty answer.

    YAMLs on disk still win when there are any. A retry directory holds only
    the cases still outstanding, and the manifest would name the whole
    batch."""
    subdir_path = Path(yaml_root) / subdir
    stems = [y.stem for y in subdir_path.glob("*.yaml")] if subdir_path.is_dir() else []
    if not stems:
        from ln3d_pipeline.materialize import MaterializeError, case_stems

        try:
            stems = case_stems(Path(yaml_root).parent, subdir_path.name)
        except MaterializeError:
            stems = []
    for stem in stems:
        case_id = parse_case_stem(stem)
        if case_id is not None:
            yield case_id


def pair_key(ligand_id: str, target_id: str) -> str:
    """Stable string key for a (Ligand ID, Target ID) pair, used as the
    row key in run_ledger.csv / uploaded_registry.csv."""
    return f"{ligand_id}_{target_id}"
