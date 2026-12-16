"""
How a farm's cases are run -- the axis beside *which tool* runs them.

A farm varies in two independent ways. **What** runs on each case is the
predictor's business: Boltz-2, AlphaFold2 and HADDOCK3 each write their own
`single_case.sh` (`connectors.base.Predictor.write_runner`). **How** those
cases are fanned out is an executor's: META-Farm, a plain Slurm array, a
process pool on a workstation, GNU Parallel. Any predictor runs on any
executor, because the two meet at one narrow seam:

* the runner is invoked as `single_case.sh table.dat <i>`, from the farm
  directory, once per case;
* it appends `<case_id> <exit status> <reason>` to
  `STATUSES/status.$METAJOB_ID`, where `$METAJOB_ID` names one concurrent
  worker -- the array task under Slurm, `$LN3DP_WORKER_ID` otherwise.

Stage C reads **only** `table.dat` and `STATUSES/` (`framework.farm_status`
never looks at anything else), so the classification, the reason codes,
`retry_policy.decide`, round chaining and the OOM memory bump are the same
on every executor, unchanged. That is why a new executor is mostly a
question of submission.

There are two kinds, and the difference decides how a run is chained:

* **has_scheduler = True.** `submit` returns as soon as the work is queued.
  Nothing is left running on the submitting machine; the next stage is
  submitted held behind the farm with a Slurm dependency.
* **has_scheduler = False.** `submit` returns only once every case has run,
  so the next stage can simply be called -- `chain` runs it in this
  process. A run on a workstation is one foreground process from Stage B to
  Stage D.

`chain` is the one addition to the interface the plan sketched
(`prepare`, `submit`, `poll`, `cancel`). Stage B and Stage C each start the
stage after them, and without a scheduler there is nothing to hand that to.
"""

import subprocess
from pathlib import Path
from typing import List, Optional, Sequence

from ln3d_pipeline.connectors.base import Availability, FarmResources
from ln3d_pipeline.slurm_utils import submit_sbatch


class ExecutorError(RuntimeError):
    """An executor that cannot be used, named, or reached."""


class Executor:
    """One way of running a farm's cases. Subclasses fill in each method."""

    #: Registry key, and the value of the `executor` setting that selects it.
    name: str = ""
    #: One line for `ln3dp-doctor`.
    description: str = ""
    #: See the module docstring: True when `submit` returns before the work
    #: is done and later stages are chained through the scheduler.
    has_scheduler: bool = True

    def detect(self) -> bool:
        """Whether this executor would work here. Cheap, and never submits
        anything -- `auto` asks every executor in turn."""
        raise NotImplementedError

    def availability(self) -> Availability:
        """`detect`, with the detail and remedy `ln3dp-doctor` prints."""
        raise NotImplementedError

    def prepare(self, farm_dir: Path, resources: FarmResources, *,
                dependency: Optional[str] = None) -> None:
        """Write whatever this executor needs into a farm directory that
        already holds `table.dat` and the predictor's `single_case.sh`.

        `dependency` is a Slurm dependency expression (`afterok:12:13`) for
        a farm that must not start until another has finished -- HADDOCK3
        docking structures a folding farm writes. An executor with no
        scheduler runs farms one after another anyway, so it ignores it.
        """
        raise NotImplementedError

    def submit(self, farm_dir: Path, n_cases: int) -> List[str]:
        """Start the farm. Returns job ids for a `--dependency`, or a
        synthetic id for an executor with no scheduler."""
        raise NotImplementedError

    def poll(self, job_ids: Sequence[str]) -> bool:
        """Whether every job is finished. One query per call: never put
        this in a tight loop against a shared scheduler."""
        raise NotImplementedError

    def cancel(self, job_ids: Sequence[str]) -> None:
        """Stop jobs that `submit` started."""
        raise NotImplementedError

    def chain(self, script: Path, args: Sequence[str], *,
              after: Optional[Sequence[str]] = None,
              dependency_type: str = "afterany",
              sbatch_overrides: Optional[Sequence[str]] = None) -> str:
        """Start the stage after this one -- Stage C after a farm, Stage D
        after the last round. `script` is the stage's `slurm/*.sh`."""
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} {self.name}>"


def job_header(resources: FarmResources, *, dependency: Optional[str] = None,
               directives: Sequence[str] = ()) -> str:
    """The `#SBATCH` block, module loads and venv activation every Slurm
    farm job opens with.

    Shared by META-Farm's `job_script.sh` and the plain array job, so the
    two ask for the same resources the same way. Resources come from the
    backend, not from globals, because they differ in kind: Boltz-2 wants a
    GPU, HADDOCK3 is CPU-parallel. A CPU backend gets **no**
    `--gpus-per-node` directive at all; an empty or zero one is a
    submission error, not a way of asking for nothing.

    The venv sourced here is always the PROJECT's, even for a backend that
    lives in its own. The job runs this pipeline's orchestration and
    consolidation code; the backend's own environment is entered by the
    runner script, per command.

    Every directive is emitted before the first command, because Slurm
    stops reading `#SBATCH` lines at the first line that is not a comment:
    a dependency written after `module load` would be silently ignored, and
    a docking farm would start before any structure existed.

    A dependency always comes with `--kill-on-invalid-dep=yes`. The only
    dependency a farm carries is `afterok` on the folding farms, and a
    folding metajob that reaches its walltime exits non-zero -- routinely,
    which is why everything else in the chain uses `afterany`. Slurm's
    default for a dependency that can then never be met is to leave the job
    **pending forever** (reason DependencyNeverSatisfied), and Nibi's
    slurm.conf does not change that default. Stage C waits on every farm of
    the round, so the whole run would stop there with no error and no QA
    report. Cancelled instead, the docking farm terminates, Stage C runs,
    and its cases -- never started, so NOT_RUN -- are retried next round.
    """
    from ln3d_pipeline.config import cluster_settings as settings

    module_lines = "".join(f"module load {m}\n" for m in settings.MODULES)
    gpu_line = f"#SBATCH --gpus-per-node={resources.gpu_spec}\n" if resources.gpu_spec else ""
    dependency_line = (
        f"#SBATCH --dependency={dependency}\n#SBATCH --kill-on-invalid-dep=yes\n"
        if dependency else ""
    )
    extra = "".join(f"#SBATCH {d}\n" for d in directives)
    return f"""#!/bin/bash
#SBATCH -A {settings.SLURM_ACCOUNT}
#SBATCH -t {resources.runtime}
{dependency_line}{gpu_line}#SBATCH --cpus-per-task={resources.cpus_per_task}
#SBATCH --mem={resources.mem}
#SBATCH --mail-user={settings.MAIL_USER}
#SBATCH --mail-type={settings.MAIL_TYPE}
{extra}
{module_lines}source {settings.VENV_PATH}/bin/activate
"""


class SchedulerExecutor(Executor):
    """The part every Slurm-backed executor shares: stages are chained with
    dependencies, finished jobs are asked of `squeue`, and cancelling is
    `scancel`."""

    has_scheduler = True

    def chain(self, script, args, *, after=None, dependency_type="afterany",
              sbatch_overrides=None) -> str:
        return submit_sbatch(
            script, list(args),
            dependency_job_ids=list(after) if after else None,
            dependency_type=dependency_type,
            sbatch_overrides=list(sbatch_overrides or []),
        )

    def poll(self, job_ids) -> bool:
        """True once none of the jobs is pending or running.

        A finished job ages out of `squeue` after a few minutes, and asking
        for a single id that has aged out is an error ("Invalid job id
        specified") rather than an empty answer -- which means it is done.
        """
        job_ids = [str(j) for j in job_ids if str(j)]
        if not job_ids:
            return True
        done = subprocess.run(
            ["squeue", "--noheader", "--format=%i", f"--jobs={','.join(job_ids)}"],
            capture_output=True, text=True,
        )
        if done.returncode == 0:
            return not done.stdout.strip()
        if "Invalid job id" in done.stderr:
            return True
        raise ExecutorError(f"squeue failed: {done.stderr.strip()}")

    def cancel(self, job_ids) -> None:
        job_ids = [str(j) for j in job_ids if str(j)]
        if job_ids:
            subprocess.run(["scancel", *job_ids], check=True,
                           capture_output=True, text=True)


#: The stages an executor with no scheduler runs in-process, by the script a
#: Slurm executor would have submitted. Only the two that are ever chained:
#: Stage C after a farm, Stage D after the last round.
INLINE_STAGES = {
    "stage_c_orchestrate.sh": "ln3d_pipeline.orchestrate",
    "stage_d_consolidate.sh": "ln3d_pipeline.consolidate_and_qa",
}


class NoSchedulerExecutor(Executor):
    """The part every executor with no scheduler shares.

    `submit` returns only once every case has run, so by the time anything
    asks, every job is finished and there is nothing left to cancel. And the
    next stage is simply called: Stage C in the same process as the farm it
    classifies, Stage D in the same process as the last Stage C. A run is
    one foreground process from Stage B to the QA report.
    """

    has_scheduler = False

    def poll(self, job_ids) -> bool:
        return True

    def cancel(self, job_ids) -> None:
        return None

    def chain(self, script, args, *, after=None, dependency_type="afterany",
              sbatch_overrides=None) -> str:
        """Run the stage now, in this process, by calling its `main`.

        Its stdout goes to stderr meanwhile. Stage B's stdout is one line of
        JSON that bin/submit_pipeline.sh parses, and the stages chained
        beneath it print progress -- which belongs on the terminal, live,
        not appended to that line hours later.

        `after`, `dependency_type` and `sbatch_overrides` mean nothing here:
        the farm this follows has already finished.
        """
        import contextlib
        import importlib
        import sys

        name = Path(script).name
        if name not in INLINE_STAGES:
            raise ExecutorError(
                f"{self.name} cannot run {name} in-process; it knows "
                f"{', '.join(sorted(INLINE_STAGES))}")
        module = importlib.import_module(INLINE_STAGES[name])
        with contextlib.redirect_stdout(sys.stderr):
            module.main(list(args))
        return "inline"
