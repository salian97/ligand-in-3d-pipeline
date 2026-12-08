"""
Where HADDOCK3's paratope restraints come from (paper section 2.9).

HADDOCK3 is *information-driven* docking: it must be told which residues form
the interface. On the antibody side that set is the paratope, and this module
is the one place that decides it.

**Three sources, in strict precedence order.** Decided 2026-12-08:

1. ``Paratope Residues`` in the input. A curator who has read the structure
   knows more than any predictor, so an explicit answer always wins and no
   predictor is invoked at all.
2. **ProABC-2**, when its virtualenv is installed. This is what the manuscript
   names, and it is a real paratope predictor rather than a geometric rule.
3. **CDR ∩ solvent accessibility**, the fallback. Number the antibody, take the
   CDR positions, keep the ones with side-chain relative accessibility above a
   cutoff. This is exactly what BonvinLab's own antibody and nanobody tutorials
   do, and it needs nothing beyond HADDOCK3 itself.

**A failed predictor is never silently downgraded.** If ProABC-2 is installed
and fails, that is a case failure with a reason code -- not a quiet fall
through to the weaker rule. Two runs that report the same thing must have done
the same thing, or the results table stops meaning anything. Which source was
actually used is recorded on every `Paratope` so a row can always explain
itself.

**Why this is a module and not a method on the connector.** The source is a
property of the *case*, not of the backend: the same HADDOCK3 run can take a
curated paratope for one row and a predicted one for the next.
"""

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.connectors.base import run_in_venv, venv_python

#: Source labels, recorded on every result and written to the results table.
FROM_INPUT = "input"
FROM_PROABC2 = "proabc2"
FROM_CDR = "cdr_accessibility"

#: ProABC-2 calls a residue part of the paratope when its general
#: antigen-interaction probability `pt` clears this. 0.4 is the tool's own
#: default for listing active residues.
DEFAULT_PT_THRESHOLD = 0.4

#: Relative *side-chain* accessibility above which a CDR residue counts as
#: exposed. 0.4 is the cutoff BonvinLab's nanobody tutorial uses with
#: `haddock3-restraints calc_accessibility`.
DEFAULT_ACCESSIBILITY_CUTOFF = 0.4

#: CDR positions by numbering scheme. These are *numbering* ranges, not
#: sequence offsets: they are only meaningful against a structure that carries
#: antibody numbering, which is why `cdr_paratope` refuses an unnumbered one
#: rather than counting residues from the start and quietly selecting the
#: wrong loops.
#:
#: IMGT is uniform across heavy and light chains, which is why it is the
#: default. Chothia is included because ProABC-2 reports in it.
CDR_RANGES: Dict[str, Dict[str, Sequence[range]]] = {
    "imgt": {
        "H": (range(27, 39), range(56, 66), range(105, 118)),
        "L": (range(27, 39), range(56, 66), range(105, 118)),
    },
    "chothia": {
        "H": (range(26, 33), range(52, 57), range(95, 103)),
        "L": (range(24, 35), range(50, 57), range(89, 98)),
    },
}

#: The highest residue number antibody numbering assigns within an Fv. A chain
#: whose numbering runs past this is not antibody-numbered -- almost certainly
#: it is numbered 1..N from the construct's first residue -- and applying CDR
#: ranges to it would select arbitrary positions.
MAX_FV_POSITION = 150


class ParatopeUnavailable(RuntimeError):
    """No paratope could be established for a case.

    Raised rather than returning an empty set, because an empty paratope is
    not a smaller restraint file -- it is blind docking, which is the thing
    Boltz-2 exists for in this pipeline.
    """


@dataclass
class Paratope:
    """Paratope residues, and an auditable record of where they came from."""

    residues: List[int]
    source: str
    detail: str = ""
    per_chain: Dict[str, List[int]] = field(default_factory=dict)

    def __post_init__(self):
        self.residues = sorted({int(r) for r in self.residues})

    def __bool__(self) -> bool:
        return bool(self.residues)


# --- ProABC-2 ---------------------------------------------------------------

def read_proabc2_predictions(path, threshold: float = DEFAULT_PT_THRESHOLD) -> List[int]:
    """Residue numbers ProABC-2 calls paratope, from one `*-pred.csv`.

    The file carries `Chothia, Sequence, pt, hb, hy`, and in `--structure`
    mode also `PDB_resid`. `pt` is the general antigen-interaction
    probability; `hb` and `hy` are hydrogen-bond and hydrophobic
    probabilities, deliberately ignored here because HADDOCK3's ambiguous
    restraints do not distinguish interaction types.

    **`PDB_resid` wins when present.** It is the structure's own numbering,
    so using it removes a renumbering step between the predictor and the
    restraints file -- and a renumbering step is where an off-by-one becomes
    a differently-docked complex rather than a crash.
    """
    path = Path(path)
    if not path.is_file():
        raise ParatopeUnavailable(f"ProABC-2 wrote no predictions at {path}")

    residues: List[int] = []
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "pt" not in reader.fieldnames:
            raise ParatopeUnavailable(
                f"{path} does not look like ProABC-2 output; expected a 'pt' "
                f"column, found {reader.fieldnames}"
            )
        numbering = "PDB_resid" if "PDB_resid" in reader.fieldnames else "Chothia"
        for row in reader:
            try:
                probability = float(row["pt"])
            except (TypeError, ValueError):
                continue
            if probability < threshold:
                continue
            # Numbering can carry an insertion code (100A). Keep the numeric
            # part: HADDOCK3's restraint format addresses residue numbers.
            match = re.match(r"\s*(-?\d+)", str(row.get(numbering, "")))
            if match:
                residues.append(int(match.group(1)))
    return sorted(set(residues))


def proabc2_available(venv=None) -> bool:
    """Whether ProABC-2's virtualenv exists and holds the tool."""
    root = Path(venv or cluster_settings.PROABC2_VENV).expanduser()
    return (root / "bin" / "proabc2").is_file()


def proabc2_paratope(structure, work_dir, heavy_chain: str = "H",
                     light_chain: str = "L", venv=None,
                     threshold: float = DEFAULT_PT_THRESHOLD) -> Paratope:
    """Predict the paratope with ProABC-2, from a structure.

    Structure mode rather than the two-FASTA mode, because it is the only one
    that returns `PDB_resid` -- see `read_proabc2_predictions`.

    ProABC-2 requires both a heavy and a light chain, so this cannot serve a
    single-domain antibody. That is the same chain-count fact routing already
    turns on, and it is why single-domain rows never reach here.
    """
    root = Path(venv or cluster_settings.PROABC2_VENV).expanduser()
    if venv_python(root) is None or not proabc2_available(root):
        raise ParatopeUnavailable(
            f"ProABC-2 is not installed at {root}; run `ln3dp-doctor` for the "
            f"install command"
        )

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    # The tool requires its input to sit inside the working folder it is given.
    local = work_dir / Path(structure).name
    if Path(structure).resolve() != local.resolve():
        local.write_bytes(Path(structure).read_bytes())

    finished = run_in_venv(root, [
        "proabc2", str(work_dir),
        "--structure", local.name,
        "--heavy-chain", heavy_chain,
        "--light-chain", light_chain,
    ], cwd=str(work_dir))
    if finished.returncode != 0:
        raise ParatopeUnavailable(
            f"ProABC-2 failed on {local.name}: "
            f"{(finished.stderr or finished.stdout).strip()[-400:]}"
        )

    per_chain = {}
    for label, name in (("H", "heavy-pred.csv"), ("L", "light-pred.csv")):
        per_chain[label] = read_proabc2_predictions(work_dir / name, threshold)
    residues = sorted({r for rs in per_chain.values() for r in rs})
    if not residues:
        raise ParatopeUnavailable(
            f"ProABC-2 ran but called no residue paratope at pt >= {threshold}"
        )
    return Paratope(
        residues=residues, source=FROM_PROABC2,
        detail=f"pt >= {threshold}", per_chain=per_chain,
    )


# --- CDR and accessibility --------------------------------------------------

#: `haddock3-restraints calc_accessibility` logs its answer, one line per
#: chain: ``... INFO - Chain A - 1,2,3,5,8``. Deliberately anchored on
#: ``Chain <id> - <digits>`` so it cannot match the earlier summary line
#: ``Chain: A - 112 residues``, which has a colon and a word.
_ACCESSIBILITY_LINE = re.compile(r"Chain\s+(\S+)\s+-\s+([\d,]+)\s*$")


def parse_accessibility(output: str) -> Dict[str, List[int]]:
    """{chain id: exposed residue numbers} from calc_accessibility's log."""
    found: Dict[str, List[int]] = {}
    for line in output.splitlines():
        match = _ACCESSIBILITY_LINE.search(line)
        if match:
            chain = match.group(1)
            numbers = [int(n) for n in match.group(2).split(",") if n.strip()]
            found[chain] = sorted(set(numbers))
    return found


def accessible_residues(structure, cutoff: float = DEFAULT_ACCESSIBILITY_CUTOFF,
                        venv=None) -> Dict[str, List[int]]:
    """Solvent-exposed residues per chain, via HADDOCK3's own tool.

    Computed with `haddock3-restraints calc_accessibility` rather than with
    biopython here, for the same reason `write_ambig_tbl` shells out to
    `haddock-restraints`: the restraints decide the docking, so the numbers
    that feed them should come from the docking program's own definition of
    accessibility rather than from a second implementation that agrees with
    it only approximately.
    """
    root = Path(venv or cluster_settings.HADDOCK3_VENV).expanduser()
    if venv_python(root) is None:
        raise ParatopeUnavailable(
            f"HADDOCK3 is not installed at {root}, so accessibility cannot be "
            f"computed; run `ln3dp-doctor`"
        )
    finished = run_in_venv(root, [
        "haddock3-restraints", "calc_accessibility",
        str(Path(structure)), "--cutoff", str(cutoff),
    ])
    combined = (finished.stdout or "") + "\n" + (finished.stderr or "")
    found = parse_accessibility(combined)
    if finished.returncode != 0 and not found:
        raise ParatopeUnavailable(
            f"calc_accessibility failed on {structure}: "
            f"{combined.strip()[-400:]}"
        )
    return found


def looks_antibody_numbered(residues: Sequence[int]) -> bool:
    """Whether a chain's residue numbers could be antibody numbering.

    A deliberately weak test, and that is the point: it is here to catch the
    common and silent failure of handing in a structure numbered 1..N from
    the construct's first residue, where CDR ranges would select arbitrary
    positions and nothing would look wrong. It cannot verify that numbering
    is *correct*, only that it is not obviously absent.
    """
    numbers = [int(r) for r in residues]
    if not numbers:
        return False
    return max(numbers) <= MAX_FV_POSITION


def cdr_paratope(structure, chains: Optional[Dict[str, str]] = None,
                 scheme: str = "chothia",
                 cutoff: float = DEFAULT_ACCESSIBILITY_CUTOFF,
                 venv=None) -> Paratope:
    """CDR residues that are also solvent-exposed.

    `chains` maps a structure chain id to its kind, `"H"` or `"L"`, e.g.
    ``{"A": "H", "B": "L"}``. Defaults to treating chain `H` as heavy and `L`
    as light.

    This is BonvinLab's own fallback: their nanobody tutorial takes exactly
    this intersection at a 0.4 relative side-chain cutoff rather than running
    a paratope predictor.
    """
    scheme = scheme.lower()
    if scheme not in CDR_RANGES:
        raise ParatopeUnavailable(
            f"unknown numbering scheme {scheme!r}; known: "
            f"{', '.join(sorted(CDR_RANGES))}"
        )
    chains = chains or {"H": "H", "L": "L"}

    exposed = accessible_residues(structure, cutoff=cutoff, venv=venv)
    per_chain: Dict[str, List[int]] = {}
    unnumbered = []
    for chain_id, kind in chains.items():
        available = exposed.get(chain_id)
        if not available:
            continue
        if not looks_antibody_numbered(available):
            unnumbered.append(chain_id)
            continue
        positions = set()
        for loop in CDR_RANGES[scheme][kind.upper()]:
            positions.update(loop)
        hits = sorted(set(available) & positions)
        if hits:
            per_chain[chain_id] = hits

    if unnumbered and not per_chain:
        raise ParatopeUnavailable(
            f"chain(s) {', '.join(unnumbered)} are not antibody-numbered "
            f"(residue numbers run past {MAX_FV_POSITION}), so {scheme} CDR "
            f"positions would select arbitrary residues. Renumber the "
            f"structure, or give the paratope explicitly in the input."
        )

    residues = sorted({r for rs in per_chain.values() for r in rs})
    if not residues:
        raise ParatopeUnavailable(
            f"no {scheme} CDR residue is exposed above a relative side-chain "
            f"accessibility of {cutoff} in {Path(structure).name}"
        )
    return Paratope(
        residues=residues, source=FROM_CDR,
        detail=f"{scheme} CDRs, side-chain accessibility >= {cutoff}",
        per_chain=per_chain,
    )


# --- The chain --------------------------------------------------------------

def resolve_paratope(row: dict, structure=None, work_dir=None,
                     chains: Optional[Dict[str, str]] = None,
                     scheme: str = "chothia",
                     allow_proabc2: bool = True,
                     proabc2_venv=None, haddock3_venv=None) -> Paratope:
    """The paratope for one case, by the agreed precedence.

    Input column, then ProABC-2 if installed, then CDR ∩ accessibility.

    **ProABC-2 failing is not a reason to fall back.** If its virtualenv is
    present then the user chose it, and silently substituting a weaker rule
    would make two runs that report the same thing have done different ones.
    A missing install is a different matter and does fall through, because
    then nobody chose anything.
    """
    from ln3d_pipeline.schema import paratope_residues

    declared = paratope_residues(row)
    if declared:
        return Paratope(
            residues=declared, source=FROM_INPUT,
            detail="given in the input",
        )

    if structure is None:
        raise ParatopeUnavailable(
            "this row gives no Paratope Residues and no structure was "
            "supplied, so there is nothing to predict a paratope from"
        )

    if allow_proabc2 and proabc2_available(proabc2_venv):
        # Deliberately no try/except: an installed ProABC-2 that fails is a
        # case failure, not a downgrade.
        return proabc2_paratope(
            structure, work_dir or Path(structure).parent,
            venv=proabc2_venv,
            **_chain_labels(chains),
        )

    return cdr_paratope(
        structure, chains=chains, scheme=scheme, venv=haddock3_venv,
    )


def _chain_labels(chains: Optional[Dict[str, str]]) -> dict:
    """ProABC-2's --heavy-chain / --light-chain from a chain map."""
    if not chains:
        return {}
    labels = {}
    for chain_id, kind in chains.items():
        if kind.upper() == "H":
            labels["heavy_chain"] = chain_id
        elif kind.upper() == "L":
            labels["light_chain"] = chain_id
    return labels
