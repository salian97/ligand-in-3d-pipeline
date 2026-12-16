"""
Executors: how a farm's cases are run. See `executors.base` for the seam.

    from ln3d_pipeline import executors
    executor = executors.resolve()          # the `executor` setting, or auto
    executor.prepare(farm_dir, resources)
    job_ids = executor.submit(farm_dir, n_cases)

The `executor` setting (`LN3DP_EXECUTOR`) names one, or is `auto`, which
takes the first in AUTO_ORDER that `detect()`s as usable here. The order is
stated rather than derived from the registry, for the same reason the
backends' submission order is: the most capable option on a machine should
win, and that is a decision, not an accident of dictionary order.

A run records the executor it resolved in `orchestration_state.json`, and
every retry round reads it back from there rather than resolving again --
a run that started under META-Farm must not finish under something else
because a module was or was not loaded in the job that ran Stage C.
"""

from typing import Dict, List, Optional

from ln3d_pipeline.executors.base import Executor, ExecutorError
from ln3d_pipeline.executors.local import LocalExecutor
from ln3d_pipeline.executors.metafarm import MetaFarmExecutor
from ln3d_pipeline.executors.parallel import ParallelExecutor
from ln3d_pipeline.executors.slurm import SlurmArrayExecutor

EXECUTORS: Dict[str, Executor] = {
    executor.name: executor
    for executor in (
        MetaFarmExecutor(),
        SlurmArrayExecutor(),
        LocalExecutor(),
        ParallelExecutor(),
    )
}

#: What `auto` tries, most capable first. META-Farm before plain Slurm
#: because its load balancing is real and already proven on these runs;
#: plain Slurm is what a cluster without it gets; and a machine with no
#: scheduler at all runs locally, which always works, so it is last.
AUTO_ORDER = ("metafarm", "slurm", "local")
#: `parallel` is deliberately absent: where it works, `local` does the same
#: job with nothing to install, so it runs only when named.

AUTO = "auto"


def get(name: str) -> Executor:
    """The executor registered under `name`. Raises if there is none."""
    try:
        return EXECUTORS[name]
    except KeyError:
        known = ", ".join([AUTO, *sorted(EXECUTORS)])
        raise ExecutorError(
            f"no executor called {name!r}. Known: {known}. "
            f"Set it with LN3DP_EXECUTOR or `executor = ...` in the config file."
        ) from None


def detect() -> Optional[Executor]:
    """What `auto` would choose here, or None if nothing is usable."""
    for name in AUTO_ORDER:
        executor = EXECUTORS.get(name)
        if executor is not None and executor.detect():
            return executor
    return None


def resolve(name: Optional[str] = None) -> Executor:
    """The executor a run should use: `name`, else the setting, with `auto`
    detected. Raises ExecutorError rather than guessing."""
    if name is None:
        from ln3d_pipeline.config import cluster_settings
        name = cluster_settings.EXECUTOR
    name = str(name).strip().lower()
    if name != AUTO:
        return get(name)
    found = detect()
    if found is None:
        tried = ", ".join(AUTO_ORDER)
        raise ExecutorError(
            f"executor = auto, and none of {tried} is usable here. "
            f"Run `ln3dp-doctor` to see what each needs."
        )
    return found


def names() -> List[str]:
    return [AUTO, *EXECUTORS]


__all__ = [
    "AUTO", "AUTO_ORDER", "EXECUTORS", "Executor", "ExecutorError",
    "detect", "get", "names", "resolve",
]
