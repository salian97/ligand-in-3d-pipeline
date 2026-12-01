"""
What a connector is, and what the pipeline may assume about one.

Ln3DP calls out to external tools that it deliberately does not bundle:
each is installed as an optional dependency under its own licence (see
pyproject.toml's extras), and two of them -- CNS and AlphaFold3's weights --
cannot be installed automatically at all, for licensing rather than technical
reasons. A connector is this project's half of that arrangement: it says what
a tool is for, whether it is usable on this machine, which ligand types it
applies to, and if it is missing, exactly what to run.

Connectors come in two kinds, and the difference is what makes one of them
cheap:

* a **Predictor** turns prepared inputs into structures. It needs a farm, a
  scheduler, reason codes and a retry policy.
* a **Validator** reads a finished structure and reports columns about it.
  It needs none of those -- it runs inside Stage D against the structures
  already on disk.

Probing is deliberately cheap and never imports the tool it is asking about.
Importing Boltz pulls in torch and CUDA, which is not something a command
whose whole job is to print a table should do.
"""

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from typing import Optional, Tuple


class ValidationSkipped(Exception):
    """Raised by a validator that cannot assess this particular structure.

    Distinct from a failure. DockQ without a reference, or PRODIGY given a
    complex with one polymer chain, has not gone wrong -- it has correctly
    declined. The driver records the reason and does not count the tool as
    having run, so a column of blanks is never mistaken for a column of
    measurements.
    """


@dataclass(frozen=True)
class Availability:
    """Whether a connector can run here, and if not, what to do about it."""

    name: str
    installed: bool
    version: str = ""
    detail: str = ""
    remedy: str = ""

    @property
    def status(self) -> str:
        if self.installed:
            return self.version or "present"
        return "MISSING"


def distribution_version(distribution: str) -> Optional[str]:
    """The installed version of a distribution, or None if it is absent.

    Reads packaging metadata rather than importing, so this stays fast and
    cannot be derailed by a package that raises on import -- a real
    possibility for GPU libraries on a machine with no GPU.
    """
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None


def module_is_importable(module: str) -> bool:
    """Whether a module could be imported, without importing it.

    The fallback for a tool installed in a way that leaves no distribution
    metadata -- on Alliance clusters some software arrives as an environment
    module rather than a wheel.
    """
    try:
        return find_spec(module) is not None
    except (ImportError, ValueError):
        return False


class Connector:
    """Base for every external tool the pipeline can call out to.

    Subclasses stay thin on purpose. A connector's job is to describe itself
    and report whether it is usable; actually running it belongs to whichever
    stage owns that kind of work.
    """

    #: Short identifier, used as the registry key and in `ln3dp-doctor`.
    name: str = ""
    #: One line saying what this tool does, for the doctor's output.
    role: str = ""
    #: The paper section this tool is described in, so a reader can connect
    #: the code to the manuscript.
    paper_section: str = ""
    #: Ligand types this connector applies to. Empty means all of them.
    ligand_types: Tuple[str, ...] = ()
    #: The pyproject extra that installs it, if one does.
    extra: str = ""

    def applies_to(self, ligand_type) -> bool:
        return not self.ligand_types or str(ligand_type) in self.ligand_types

    def availability(self) -> Availability:
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} {self.name}>"


class Predictor(Connector):
    """A backend that turns prepared inputs into predicted structures.

    Deliberately minimal. The farm-construction surface -- how a backend
    writes table.dat, what its runner script contains, which reason codes it
    emits, how its results consolidate -- is **not** specified here, because
    Boltz-2 is currently the only implementation and an interface designed
    against a single example is a guess dressed up as a design. Phase 15's
    HADDOCK3 connector is what will shape that half, with two real
    implementations to generalise from.

    What *is* specified is the part the pipeline already needs from more than
    one backend today: the prefix a backend's farm directories carry. Stage D
    finds farms by globbing for those prefixes, and a backend missing from
    the registry is a farm that consolidation silently never sees.
    """

    #: Directory-name prefix for this backend's farms under `round_N/`.
    farm_prefix: str = ""


class Validator(Connector):
    """A tool that reads a finished structure and reports columns about it.

    Validators need no scheduler, no GPU and no retry policy: they run inside
    Stage D against `consolidated/cif/`, which is why they are the cheap half
    of this interface and the half that gets filled in first.
    """

    #: Columns this validator contributes to the validation report.
    columns: Tuple[str, ...] = ()

    def validate(self, structure_path, row: dict) -> dict:
        """Assess one structure. Returns {column: value} for `columns`."""
        raise NotImplementedError
