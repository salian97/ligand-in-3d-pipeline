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
    for connector in (BoltzPredictor(), Haddock3Predictor())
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


def route_for(ligand_type) -> Optional[Predictor]:
    """The one backend that handles this ligand type, or None.

    Routing has to be unambiguous: a subdirectory is submitted to a single
    backend, so a row claimed by two of them could not be placed anywhere. If
    that happens it is a registry mistake rather than a data problem, so it
    raises here instead of quietly picking the first -- the alternative is a
    run that silently sends half its antibodies to the wrong tool.

    None means no backend claims the type, which the caller reports against
    the offending rows rather than treating as a crash.
    """
    candidates = predictors_for(ligand_type)
    if not candidates:
        return None
    if len(candidates) > 1:
        raise ValueError(
            f"ligand type {ligand_type!r} is claimed by more than one backend "
            f"({', '.join(c.name for c in candidates)}); routing must pick exactly one"
        )
    return candidates[0]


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
