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

import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from enum import Enum
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple


class ExecutionEnvironment(str, Enum):
    """How a connector's tool is reached.

    Not every tool can share our interpreter, and the reasons differ. This is
    the same axis every established workflow system carries -- Nextflow's
    per-process `container`, Snakemake's per-rule `conda:` -- and it is here
    for the same reason: tools that will not coexist have to be kept apart,
    and the pipeline has to know which kind of apart.
    """

    #: Importable alongside us. Boltz-2 and the three validators, all verified
    #: to coexist with numpy 1.26.
    IN_PROCESS = "in_process"

    #: Its own virtualenv, invoked as a subprocess. For a conflict that is
    #: only about Python package versions -- HADDOCK3 needs numpy >= 2 while
    #: Boltz-2 runs on 1.26, but both are happy on Python 3.11. AlphaFold2
    #: (jaxlib against torch) and ProABC-2 (pandas < 3 against our pandas 3)
    #: are the same kind of conflict.
    VENV = "venv"

    #: A container. For a conflict a virtualenv cannot fix, because it is not
    #: only about packages: the tool needs an interpreter or system libraries
    #: the cluster does not have. No connector uses it now. ProABC-2 did until
    #: v1.0.1, because v0.1.2 pinned Python 3.7 and this cluster has none.
    CONTAINER = "container"


#: Environment variables that silently undo isolation.
#:
#: Snakemake deactivates these for any job using an isolated environment, and
#: the reason applies exactly here: `module load` sets PYTHONPATH and our own
#: virtualenv sets VIRTUAL_ENV, so a subprocess that inherits our environment
#: finds our packages first. For HADDOCK3 that means numpy 1.26 arriving
#: through the side door, and the separate venv having bought nothing.
LEAKY_VARIABLES = (
    "PYTHONPATH",
    "PYTHONHOME",
    "PYTHONSTARTUP",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "R_LIBS",
    "R_LIBS_USER",
    "PERL5LIB",
)


def clean_environment(extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """A subprocess environment with this process's Python context removed.

    Drops the search-path variables above, and takes our virtualenv's bin
    directory off PATH so the child does not find our interpreter first.
    """
    environment = {k: v for k, v in os.environ.items() if k not in LEAKY_VARIABLES}

    active_venv = os.environ.get("VIRTUAL_ENV")
    if active_venv:
        our_bin = str(Path(active_venv) / "bin")
        path_entries = [p for p in environment.get("PATH", "").split(os.pathsep) if p != our_bin]
        environment["PATH"] = os.pathsep.join(path_entries)

    if extra:
        environment.update(extra)
    return environment


def has_module_system() -> bool:
    """Whether this machine has an Lmod module system.

    The split every install instruction follows. Where there is Lmod -- an
    Alliance cluster, in practice -- software comes from `module load` and
    Python packages from the wheelhouse with `pip install --no-index`, which
    is the only route that works there for several of them. Everywhere else
    it is `python -m venv` and PyPI. One predicate, so the doctor, the setup
    wizard and every connector's remedy agree about which kind of machine
    they are on.
    """
    return bool(os.environ.get("LMOD_CMD"))


def site_remedy(cluster: str, elsewhere: str) -> str:
    """The install instruction for this kind of machine: `cluster` where
    there is a module system, `elsewhere` where there is not."""
    return cluster if has_module_system() else elsewhere


def venv_python(venv) -> Optional[Path]:
    """The interpreter inside a virtualenv, or None if there is not one."""
    candidate = Path(venv).expanduser() / "bin" / "python"
    return candidate if candidate.is_file() else None


def run_in_venv(venv, arguments: Sequence[str], **kwargs) -> subprocess.CompletedProcess:
    """Run a command inside another virtualenv, with our context scrubbed."""
    executable = Path(venv).expanduser() / "bin" / arguments[0]
    command = [str(executable), *arguments[1:]]
    kwargs.setdefault("capture_output", True)
    kwargs.setdefault("text", True)
    return subprocess.run(command, env=clean_environment(), check=False, **kwargs)


def apptainer_executable() -> Optional[str]:
    """Apptainer, if it is on PATH. On a cluster it usually needs a module."""
    return shutil.which("apptainer") or shutil.which("singularity")


def run_in_container(image, arguments: Sequence[str], binds=(), **kwargs) -> subprocess.CompletedProcess:
    """Run a command inside a container image, with our context scrubbed."""
    runtime = apptainer_executable()
    if runtime is None:
        raise FileNotFoundError(
            "apptainer is not on PATH -- on an Alliance cluster, `module load apptainer`"
        )
    command = [runtime, "exec"]
    for source in binds:
        command += ["--bind", str(source)]
    command += [str(Path(image).expanduser()), *arguments]
    kwargs.setdefault("capture_output", True)
    kwargs.setdefault("text", True)
    return subprocess.run(command, env=clean_environment(), check=False, **kwargs)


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
    #: How this tool is reached. See ExecutionEnvironment.
    environment: ExecutionEnvironment = ExecutionEnvironment.IN_PROCESS

    def applies_to(self, ligand_type) -> bool:
        return not self.ligand_types or str(ligand_type) in self.ligand_types

    def availability(self) -> Availability:
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} {self.name}>"


#: How much more memory an OOM retry asks for. Boltz-2's committed
#: MEM_PER_TASK_OOM_RETRY (375G over 250G) is this ratio; it is the default
#: for every other backend.
OOM_RETRY_MEM_FACTOR = 1.5

_MEM_UNITS = {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 * 1024}


def scale_mem(mem: str, factor: float) -> str:
    """Multiply a Slurm memory request, keeping it a valid one.

    Slurm takes an integer with an optional K/M/G/T suffix, megabytes when
    there is none. The result is rounded *up*, and written in G when it is
    a whole number of them and M otherwise -- `--mem=1.5T` is a submission
    error, so 1T scaled by 1.5 must come out as 1536G.
    """
    text = str(mem).strip().upper()
    unit = text[-1] if text and text[-1] in _MEM_UNITS else "M"
    number = text[:-1] if text and text[-1] in _MEM_UNITS else text
    try:
        megabytes = float(number) * _MEM_UNITS[unit]
    except ValueError:
        raise ValueError(f"not a Slurm memory request: {mem!r}") from None
    scaled = math.ceil(megabytes * factor)
    if scaled % 1024 == 0:
        return f"{scaled // 1024}G"
    return f"{scaled}M"


@dataclass(frozen=True)
class FarmResources:
    """What one backend's farm jobs ask the scheduler for.

    Per-backend because the two differ in kind, not degree: Boltz-2 wants a
    GPU and a great deal of host memory, while HADDOCK3 is CPU-parallel and
    asking for a GPU would queue it behind GPU jobs for no benefit, and waste
    the card if it were granted.
    """

    cpus_per_task: int
    mem: str
    runtime: str
    #: None means request no GPU at all -- the directive is omitted, not set
    #: to zero, because an empty --gpus-per-node is a submission error.
    gpu_spec: Optional[str] = None


class Predictor(Connector):
    """A backend that turns prepared inputs into predicted structures.

    The farm-construction surface was left unspecified while Boltz-2 was the
    only implementation, because an interface designed against a single
    example is a guess dressed up as a design. AlphaFold2 is the second, and
    it is what shaped `write_runner` below.

    What the pipeline needs from a backend is narrower than it first looks.
    Stage C's whole retry machinery -- `farm_status.summarize`, the reason
    codes, `retry_policy.decide`, round chaining, the memory bump -- reads
    **only** `table.dat` and `STATUSES/status.*`. So a backend has to produce
    those two files and nothing else is prescribed: how it turns a case into
    a structure is entirely its own business.
    """

    #: Directory-name prefix for this backend's farms under `round_N/`.
    farm_prefix: str = ""

    #: Whether this backend produces structures from sequence, as opposed
    #: to consuming structures someone else produced. False means it must be
    #: submitted *after* the backends that do, and held behind their jobs.
    #:
    #: Stated rather than inferred from the registry order: "boltz" happens
    #: to sort before "haddock3", which is luck -- "alphafold2" sorts first
    #: and a backend named "aardvark3" would silently break the ordering
    #: that makes docking possible at all.
    produces_structures_for_docking: bool = True

    #: Whether `write_runner` is actually implemented. False means this
    #: backend can be routed to but cannot yet be *run*.
    #:
    #: This is not the same question as `availability()`, which asks whether
    #: the user installed the tool. This asks whether *we* finished the
    #: integration. Conflating them would tell someone to install a package
    #: that would not have helped.
    #:
    #: It exists because `write_runner` is called once per farm during Stage
    #: B, so a backend that raises there takes down the entire run, not just
    #: the rows routed to it. `ln3dp-check` reads this and refuses the input
    #: up front rather than letting a run die after Stage A has written every
    #: YAML.
    runner_implemented: bool = True

    def resources(self) -> FarmResources:
        """Scheduler resources for this backend's farm jobs.

        Deliberately not defaulted: a backend that inherited Boltz-2's GPU
        request by accident would queue behind GPU jobs forever, or hold a
        card it never uses.
        """
        raise NotImplementedError(f"{type(self).__name__} must declare resources()")

    def oom_retry_mem(self) -> str:
        """Memory for this backend's one OOM-triggered retry round.

        Derived from the backend's *own* request, half as much again, so a
        backend never inherits another's: Stage C used to give every retry
        Boltz-2's 375G, which would have queued a 64G AlphaFold2 batch behind
        whole-node memory requests for no reason. Boltz-2 overrides this
        with its own setting, whose committed default is that same ratio.
        """
        return scale_mem(self.resources().mem, OOM_RETRY_MEM_FACTOR)

    def write_runner(self, farm_dir, out_dir, **options) -> None:
        """Write this backend's `single_case.sh` into `farm_dir`.

        The script is invoked as `single_case.sh <table.dat> <case index>`
        and must, for the case on that line:

        * append one line `"<case_id> <exit status> <reason>"` to
          `STATUSES/status.$METAJOB_ID` -- this is the entire contract with
          Stage C, and the reason must be a key in
          `retry_policy.REASON_DECISIONS`, which raises on an unmapped code
          precisely so a new backend cannot forget to classify its failures;
        * append one row per finished structure to
          `RESULTS/results.$METAJOB_ID.csv`, carrying at least `case` and a
          structure path, which is what Stage D consolidates.

        `$METAJOB_ID` names one concurrent worker, and must be set as

            METAJOB_ID=${LN3DP_WORKER_ID:-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}}

        so that a run with no scheduler still gives each worker its own
        files: the executors in `ln3d_pipeline.executors` that have no array
        task to name set `LN3DP_WORKER_ID` instead. Two workers appending to
        one CSV interleave their rows. `tests/test_runner_contract.py` runs
        every registered runner to check this.

        It must **not** end with `exit`. META-Farm's `task.run` invokes it
        with `source`, so an exit there ends the metajob's whole loop after
        one case rather than ending the case -- which once turned every one
        of 358 metajobs into "one batch per job" in production.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement write_runner()")


class Validator(Connector):
    """A tool that reads a finished structure and reports columns about it.

    Validators need no scheduler, no GPU and no retry policy: they run inside
    Stage D against `consolidated/structures/`, which is why they are the cheap half
    of this interface and the half that gets filled in first.
    """

    #: Columns this validator contributes to the validation report.
    columns: Tuple[str, ...] = ()

    def validate(self, structure_path, row: dict) -> dict:
        """Assess one structure. Returns {column: value} for `columns`."""
        raise NotImplementedError
