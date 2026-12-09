"""
The connector registry: which external tools this pipeline knows about.

Registering a connector here is what makes it visible to the rest of the
pipeline -- to `ln3dp-doctor`, to per-ligand-type routing, and, for a
predictor, to Stage D's search for farm directories. A backend that is not
registered is a backend whose results consolidation never finds, which is
precisely the failure this registry exists to prevent: before it, Stage D
globbed for the literal string "boltz2_farm", so any other backend's output
would have been silently invisible.

Adding a connector:

1. Write the class in its own module here, subclassing Predictor or
   Validator from `base`.
2. Add it to PREDICTORS or VALIDATORS below.
3. If it installs from PyPI, add its extra to pyproject.toml and set
   `extra` on the class so the doctor can print the install command.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ln3d_pipeline.connectors.alphafold import AlphaFold2Predictor
from ln3d_pipeline.connectors.antibody import Haddock3Predictor, ProABC2Tool
from ln3d_pipeline.connectors.base import (
    Availability,
    Connector,
    ExecutionEnvironment,
    Predictor,
    Validator,
    clean_environment,
    distribution_version,
    module_is_importable,
    run_in_container,
    run_in_venv,
)
from ln3d_pipeline.connectors.boltz import BoltzPredictor
from ln3d_pipeline.schema import PREDICTION_BACKEND_COLUMN
from ln3d_pipeline.connectors.metadata import PubChemSource
from ln3d_pipeline.connectors.structures import (
    StructureSource,
    UniProtSource,
    default_sources,
    resolve_structure,
)
from ln3d_pipeline.connectors.validators import (
    DockQValidator,
    PoseBustersValidator,
    ProdigyValidator,
)

#: Backends that produce structures. Keyed by connector name.
PREDICTORS: Dict[str, Predictor] = {
    connector.name: connector
    for connector in (BoltzPredictor(), AlphaFold2Predictor(), Haddock3Predictor())
}

#: Tools that assess finished structures. Keyed by connector name.
#: Each applies to a different set of ligand types -- see validators.py, where
#: the routing is explained. Pointing one at a complex it was not built for
#: raises rather than scoring badly.
VALIDATORS: Dict[str, Validator] = {
    connector.name: connector
    for connector in (PoseBustersValidator(), ProdigyValidator(), DockQValidator())
}


#: Tools that are neither predictors nor validators: they produce no
#: structure and assess none, but something else needs them. Registered so
#: `ln3dp-doctor` reports them in their own right, rather than a missing one
#: surfacing as a confusing failure in the tool that depends on it.
TOOLS: Dict[str, Connector] = {
    connector.name: connector
    for connector in (ProABC2Tool(), UniProtSource(), PubChemSource())
}


#: Web services that supply an already-solved or already-predicted structure,
#: in the rank order of paper section 2.4's hierarchy. Built per call rather
#: than instantiated here because each needs an HTTP client, and a module-level
#: singleton would make every test that touches the registry share one.
def structure_sources() -> List[StructureSource]:
    """The section 2.4 hierarchy: experimental, then predicted, then homology."""
    return default_sources()


def all_connectors() -> List[Connector]:
    """Every registered connector, predictors first."""
    return (list(PREDICTORS.values()) + list(VALIDATORS.values())
            + structure_sources() + list(TOOLS.values()))


def predictors_for(ligand_type) -> List[Predictor]:
    """The backends that handle this ligand type."""
    return [p for p in PREDICTORS.values() if p.applies_to(ligand_type)]


#: The backend a row goes to when more than one could take it and the input
#: expresses no preference. Boltz-2 because that is what every run did before
#: a second general-purpose predictor existed: adding AlphaFold2 must not
#: silently reroute anybody's existing work.
DEFAULT_BACKEND = "boltz"


#: Antibodies are the one ligand type whose backend is decided by neither the
#: type alone nor the molecule alone, so routing them is a table over two axes:
#: what the antibody *is*, and what the input *knows* about the interface.
#:
#: **The information axis is the one that carries the weight.** HADDOCK3 is
#: information-driven docking, and its success is bought almost entirely with
#: epitope knowledge. On the same 82 SAbDab complexes (Giulini et al.,
#: Bioinformatics 2024): a true paratope *and* epitope gives 0.66 top-1 and
#: 0.92 top-10; a vague epitope gives 0.28/0.60; and with no epitope at all --
#: BonvinLab's "All Surface" scenario, which is Ln3DP's default situation --
#: it collapses to **0.075 top-1, 0.20 top-10**. Modern co-folding reaches
#: ~0.38 at a single seed. So an antibody row with no epitope goes to Boltz-2:
#: HADDOCK3 would be the weaker method by roughly 5x, and HADDOCK's own
#: developers advise preferring AlphaFold-type methods when no epitope is
#: known.
#:
#: **Single-domain antibodies stay on Boltz-2 either way**, which is a
#: deliberate decision rather than an oversight -- see the VHH routing
#: evidence. ProABC-2 also cannot serve them: it requires a light-chain FASTA.
#: A single-domain row that *does* carry an epitope therefore has that epitope
#: unused, and `ln3dp-check` reports those rows rather than discarding them
#: quietly.
ANTIBODY_ROUTES = {
    # (antibody_format, the input knows an epitope) -> backend
    ("single_domain", False): "boltz",
    ("single_domain", True): "boltz",
    ("conventional", False): "boltz",
    ("conventional", True): "haddock3",
}

#: What an antibody row routes to when nobody derived its format. Conventional,
#: because that is where every antibody went before the split existed: a caller
#: that has not been updated keeps its old behaviour rather than silently
#: acquiring a new one.
DEFAULT_ANTIBODY_FORMAT = "conventional"


def resolve_backend(ligand_type, requested: str = "",
                    antibody_format: str = "",
                    epitope_known: bool = False) -> Tuple[Optional[Predictor], str]:
    """Which backend models this row, and why none does when none can.

    Returns `(predictor, reason)`. A reason is returned rather than raised
    because every caller has to explain the refusal to a person -- the
    checker to someone reading a report, the generator to someone reading a
    failed run -- and an exception would collapse that into a traceback.

    Until AlphaFold2 existed, a ligand type picked out exactly one backend
    and routing was a lookup. That is no longer true: **a protein complex can
    go to Boltz-2 or to AlphaFold2**, and which one is a scientific choice
    rather than a property of the data. So `requested` -- the row's
    `Prediction Backend` column -- takes precedence, and the ligand type
    decides only when the input expresses no preference.
    """
    candidates = predictors_for(ligand_type)
    requested = (requested or "").strip()

    # No ligand type at all means no ligand: fold the target on its own.
    # Routing it to the default backend is right because that is literally
    # what Boltz-2 does with a single chain, and because by the time a row
    # reaches routing, filtering has already dropped the other thing an
    # empty type could mean -- a ligand that was named but never described.
    if not str(ligand_type or "").strip() and not requested:
        default = PREDICTORS.get(DEFAULT_BACKEND)
        if default is not None:
            return default, ""

    if requested:
        chosen = PREDICTORS.get(requested)
        if chosen is None:
            known = ", ".join(sorted(PREDICTORS))
            return None, f"unknown backend {requested!r}; registered backends are {known}"
        if chosen not in candidates:
            takes = ", ".join(chosen.ligand_types) or "any ligand type"
            return None, (
                f"backend {requested!r} does not model ligand type "
                f"{str(ligand_type)!r} (it takes: {takes})"
            )
        return chosen, ""

    if str(ligand_type) == "antibody":
        fmt = (antibody_format or "").strip() or DEFAULT_ANTIBODY_FORMAT
        name = ANTIBODY_ROUTES.get((fmt, bool(epitope_known)))
        if name is None:
            known = ", ".join(sorted({f for f, _ in ANTIBODY_ROUTES}))
            return None, f"unknown antibody format {fmt!r}; expected one of {known}"
        chosen = PREDICTORS.get(name)
        if chosen is None:
            return None, (
                f"antibody format {fmt!r} routes to backend {name!r}, which is not "
                f"registered; run `ln3dp-doctor`"
            )
        return chosen, ""

    if not candidates:
        return None, f"no registered backend models ligand type {str(ligand_type)!r}"
    if len(candidates) == 1:
        return candidates[0], ""

    # Several could take it, and nobody said which. Fall back to the default
    # rather than guessing, and only complain if the default is not among
    # them -- which would be a registry mistake, not a data problem.
    default = PREDICTORS.get(DEFAULT_BACKEND)
    if default in candidates:
        return default, ""
    names = ", ".join(c.name for c in candidates)
    return None, (
        f"ligand type {str(ligand_type)!r} is claimed by {names}, none of which is "
        f"the default backend {DEFAULT_BACKEND!r}; set {PREDICTION_BACKEND_COLUMN!r} "
        f"to choose one"
    )


def route_for(ligand_type, requested: str = "",
              antibody_format: str = "",
              epitope_known: bool = False) -> Optional[Predictor]:
    """The backend that handles this ligand type, or None.

    The reason-free form of `resolve_backend`, kept because most callers only
    need the answer. None still means "nothing will run this row", and the
    caller reports that against the offending rows rather than crashing.
    """
    predictor, _ = resolve_backend(
        ligand_type, requested, antibody_format, epitope_known
    )
    return predictor


def validators_for(ligand_type) -> List[Validator]:
    """The validators that apply to a structure of this ligand type."""
    return [v for v in VALIDATORS.values() if v.applies_to(ligand_type)]


def farm_prefixes() -> Tuple[str, ...]:
    """Directory-name prefixes under which registered backends build farms.

    Stage D globs each of these. A prefix missing from here is a farm that
    consolidation cannot see, so this is deliberately derived from the
    registry rather than written out again at each call site.
    """
    return tuple(
        predictor.farm_prefix
        for predictor in PREDICTORS.values()
        if predictor.farm_prefix
    )


def farm_directories(run_dir) -> List[Path]:
    """Every farm directory in a run, whichever backend built it.

    Matches `round_*/<prefix>*` for each registered prefix, so a round's
    retry variants (`..._standard`, `..._oom_retry`) are included alongside
    the original. Sorted and de-duplicated, because two prefixes could in
    principle match the same directory.
    """
    run_dir = Path(run_dir)
    found = set()
    for prefix in farm_prefixes():
        found.update(run_dir.glob(f"round_*/{prefix}*"))
    return sorted(found)


def availability_report() -> List[Availability]:
    """One Availability per registered connector, in registry order."""
    return [connector.availability() for connector in all_connectors()]


__all__ = [
    "Availability",
    "DEFAULT_BACKEND",
    "resolve_backend",
    "Connector",
    "ExecutionEnvironment",
    "TOOLS",
    "clean_environment",
    "run_in_container",
    "run_in_venv",
    "PREDICTORS",
    "Predictor",
    "VALIDATORS",
    "Validator",
    "all_connectors",
    "availability_report",
    "distribution_version",
    "farm_directories",
    "farm_prefixes",
    "module_is_importable",
    "predictors_for",
    "route_for",
    "validators_for",
]
