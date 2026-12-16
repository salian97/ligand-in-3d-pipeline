"""
META-Farm: what every run used before Phase 23, moved here unchanged.

META-Farm (`module load meta-farm` on Alliance clusters) is a convenience
layer over `sbatch --array` -- its `submit.run` builds exactly that command
-- which adds dynamic load balancing: each metajob takes the next unclaimed
case under a lock, and stops taking new ones when its walltime is nearly
spent. That balancing is real, non-trivial behaviour, which is why this
executor calls `submit.run` rather than reimplementing it.

What it costs is portability: META-Farm exists on Alliance clusters and
nowhere else. `executors.slurm` is the same idea with no dependency beyond
Slurm itself.

Stage C deliberately bypasses META-Farm's own `resubmit.run` and
`autojob.run`, which retry everything blindly with the same resources and
no round cap -- see `ln3d_pipeline.orchestrate`.
"""

import re
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional

from ln3d_pipeline.connectors.base import Availability, FarmResources
from ln3d_pipeline.executors.base import SchedulerExecutor, job_header
from ln3d_pipeline.framework.meta_farm_integration import MetaFarmIntegration

_JOBID_RE = re.compile(r"Submitted batch job (\d+)")


def write_job_script(path: Path, resources: FarmResources,
                     dependency: Optional[str] = None) -> None:
    """Write META-Farm's job_script.sh: the shared Slurm header, then
    `task.run`, META-Farm's per-metajob loop over cases.

    Deliberately not built on MetaFarmIntegration.create_sample_job_script,
    which only generates the generic task.run boilerplate with no concept of
    GPU requests, modules, or a project venv -- those were hand-added in
    every script in the old 03-06-2026-boltz2-run and are centralized in
    `executors.base.job_header` instead.

    `dependency` is a raw Slurm dependency expression such as
    `afterok:123:124`. It exists for one case and it is structural rather
    than cosmetic: HADDOCK3 docks coordinates that a **GPU** farm produces,
    and a CPU docking farm cannot fold them itself. Holding the docking farm
    behind the folding farm is what lets the two run with the resources each
    actually needs. `afterok` rather than `afterany` deliberately -- docking
    against structures that were never written is not a degraded run, it is
    a meaningless one.
    """
    content = job_header(resources, dependency=dependency) + "\ntask.run\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    path.chmod(0o755)


def _in_modules() -> bool:
    """Whether every stage will load META-Farm before it runs.

    Each stage script loads MODULES first, so on a site with Lmod and
    meta-farm in that list, `submit.run` is on PATH by the time Stage B
    needs it even though it is not on PATH in the shell asking now. Without
    this, `auto` would pick META-Farm inside a job and plain Slurm in a
    login shell, and `ln3dp-doctor` would describe a run that is not the
    one that happens.
    """
    from ln3d_pipeline.config import cluster_settings as settings
    from ln3d_pipeline.connectors.base import has_module_system

    if not has_module_system():
        return False
    return any(str(m).split("/")[0] == "meta-farm" for m in settings.MODULES)


def _max_metajobs() -> int:
    """META-Farm's NJOBS_MAX: the MAX_FARM_JOBS setting, shared with the
    plain Slurm executor because the limit it respects is Slurm's, not
    META-Farm's -- every array task counts against the account's queue."""
    from ln3d_pipeline.config import cluster_settings as settings

    return max(1, int(settings.MAX_FARM_JOBS))


class MetaFarmExecutor(SchedulerExecutor):
    name = "metafarm"
    description = "META-Farm's submit.run: Slurm arrays, load-balanced (Alliance clusters)"

    def detect(self) -> bool:
        return bool(shutil.which("submit.run")) or _in_modules()

    def availability(self) -> Availability:
        found = shutil.which("submit.run")
        if found:
            return Availability(self.name, True, "on PATH", found)
        if _in_modules():
            return Availability(self.name, True, "module",
                                "meta-farm is in MODULES, which every stage loads")
        return Availability(
            self.name, False, detail="no submit.run on PATH",
            remedy="module load meta-farm   # Alliance clusters only; "
                   "elsewhere use the slurm executor")

    def prepare(self, farm_dir, resources, *, dependency=None) -> None:
        farm_dir = Path(farm_dir)
        write_job_script(farm_dir / "job_script.sh", resources, dependency=dependency)
        MetaFarmIntegration.create_config_h(
            output_path=str(farm_dir / "config.h"),
            whole_node=False,
            njobs_max=_max_metajobs(),
        )

    def submit(self, farm_dir, n_cases) -> List[str]:
        """`submit.run N` in META mode: one metajob per case up to the cap,
        each running cases until it runs out of them or of walltime.

        Returns the submitted job id(s), for `--dependency=afterany:...`.
        META-Farm records them in MISC/jobids; its stdout is the fallback.
        """
        farm_dir = Path(farm_dir)
        n_metajobs = min(n_cases, _max_metajobs())

        result = subprocess.run(
            ["submit.run", str(n_metajobs)],
            cwd=farm_dir,
            capture_output=True,
            text=True,
            check=True,
        )

        jobids_file = farm_dir / "MISC" / "jobids"
        if jobids_file.exists():
            job_ids = [line.strip() for line in jobids_file.read_text().splitlines()
                       if line.strip()]
            if job_ids:
                return job_ids

        job_ids = _JOBID_RE.findall(result.stdout)
        if not job_ids:
            raise RuntimeError(
                "Could not determine submitted job id(s) from either MISC/jobids "
                f"or submit.run's stdout.\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
            )
        return job_ids
