"""
Choosing where alignments come from.

Two providers, and the default is the portable one. `auto` probes rather
than assumes, and **falls back to ColabFold whenever the local search is not
fully available** -- a half-configured MMseqs2 install must never silently
become the thing a run depends on, because the failure would arrive hours in
as thousands of sequences with no alignment.

Selection, in order:

1. `LN3DP_MSA_PROVIDER` naming a provider explicitly. An explicit name that
   is not available is an **error**, not a fallback: someone asked for the
   local search, and quietly giving them the web service would mean 400,000
   requests at a free service they were trying to avoid.
2. `auto` (the default): use `mmseqs2` if every one of its requirements is
   met, otherwise `colabfold`.
"""

from typing import Dict, List

from ln3d_pipeline.msa.base import (  # noqa: F401 - re-exported
    FORMAT_A3M,
    FORMAT_CSV,
    MsaError,
    MsaProvider,
    MsaResult,
    path_for,
)
from ln3d_pipeline.msa.colabfold import ColabFoldProvider
from ln3d_pipeline.msa.mmseqs2 import MMseqs2Provider

#: Every provider, by registry key.
PROVIDERS: Dict[str, type] = {
    ColabFoldProvider.name: ColabFoldProvider,
    MMseqs2Provider.name: MMseqs2Provider,
}

#: What `auto` falls back to, and what a deployment that configures nothing
#: gets. Portable: no databases, no installs beyond Boltz itself.
DEFAULT_PROVIDER = ColabFoldProvider.name

AUTO = "auto"


def resolve_provider(requested: str = "") -> MsaProvider:
    """The provider a run should use, or a clear error saying why not."""
    from ln3d_pipeline.config import cluster_settings

    name = (requested or cluster_settings.MSA_PROVIDER or AUTO).strip().lower()

    if name and name != AUTO:
        if name not in PROVIDERS:
            raise MsaError(
                f"unknown MSA provider {name!r}; known: {', '.join(sorted(PROVIDERS))}"
            )
        provider = PROVIDERS[name]()
        availability = provider.availability()
        if not availability.installed:
            raise MsaError(
                f"MSA provider {name!r} was requested but is not usable here: "
                f"{availability.detail}\n\n{availability.remedy}"
            )
        return provider

    local = MMseqs2Provider()
    if local.availability().installed:
        return local
    return ColabFoldProvider()


def availability_report() -> List:
    """One Availability per provider, for `ln3dp-doctor`."""
    return [PROVIDERS[name]().availability() for name in sorted(PROVIDERS)]


__all__ = [
    "AUTO",
    "DEFAULT_PROVIDER",
    "PROVIDERS",
    "ColabFoldProvider",
    "MMseqs2Provider",
    "MsaError",
    "MsaProvider",
    "MsaResult",
    "availability_report",
    "resolve_provider",
    "path_for",
    "FORMAT_A3M",
    "FORMAT_CSV",
]
