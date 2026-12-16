"""
A pool of workers on this machine: Ln3DP with no scheduler at all.

For a workstation, a laptop doing input preparation, or an interactive
allocation on a GPU node. Each worker takes the next case from a shared
queue and runs the farm's own `single_case.sh` on it -- the same runner a
Slurm job runs, so the Boltz invocation, the reason codes and per-case
consolidation are the same code on every executor.

**Sizing.** A backend that wants a GPU gets one worker per visible GPU,
each pinned to its card through CUDA_VISIBLE_DEVICES; two workers on one
card would both run out of its memory. "Visible" means LOCAL_GPUS if that
names them, else CUDA_VISIBLE_DEVICES if it is set (an allocation sets it
to the cards it granted), else what `nvidia-smi -L` lists. A CPU backend
gets as many workers as its cpus_per_task fits into the cores this process
may use. LOCAL_WORKERS overrides either.

A GPU backend on a machine with no GPU is refused before anything runs,
rather than started so that every case fails, is classified, and is
retried until max_rounds. Setting LOCAL_WORKERS says you mean it -- a
stand-in `boltz` for testing, say.

**Each worker has its own files.** It runs with LN3DP_WORKER_ID set, which
the runner names STATUSES/, RESULTS/ and LOGS/ files after instead of an
array task, so two workers never append to one file.

**One foreground process.** `submit` returns when the last case finishes,
and Stage C and Stage D then run in this same process (NoSchedulerExecutor).
Nothing survives the terminal closing unless it is started under `nohup`,
`tmux` or `screen`. There is no walltime, so nothing stops a case partway;
a case interrupted with Ctrl-C has no status line and Stage C would treat
it as NOT_RUN on a rerun.

Farms that depend on each other -- HADDOCK3 docking structures Boltz-2
folds -- need no dependency here: Stage B submits them in order, and each
submit returns only once its farm is done.
"""

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from ln3d_pipeline.connectors.base import Availability
from ln3d_pipeline.executors.base import ExecutorError, NoSchedulerExecutor

#: What `prepare` leaves for `submit`, which is not given the resources.
LAUNCH_FILE = "local_farm.json"


def visible_gpus(setting: Optional[str] = None) -> List[str]:
    """The GPUs workers may be pinned to, as CUDA_VISIBLE_DEVICES entries.

    Entries are passed through as given, so a UUID or a MIG instance works
    as well as an index.
    """
    if setting is None:
        from ln3d_pipeline.config import cluster_settings
        setting = cluster_settings.LOCAL_GPUS
    text = str(setting).strip()
    if text.lower() in ("", "none"):
        return []
    if text.lower() != "auto":
        return [g.strip() for g in text.split(",") if g.strip()]

    granted = os.environ.get("CUDA_VISIBLE_DEVICES")
    if granted is not None:
        return [g.strip() for g in granted.split(",") if g.strip() and g.strip() != "-1"]

    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        done = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return []
    if done.returncode != 0:
        return []
    count = sum(1 for line in done.stdout.splitlines() if line.startswith("GPU "))
    return [str(i) for i in range(count)]


def available_cpus() -> int:
    """Cores this process may use -- an allocation's, not the node's."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS has no affinity call
        return os.cpu_count() or 1


def plan_workers(wants_gpu: bool, cpus_per_task: int, n_cases: int) -> List[Optional[str]]:
    """One entry per worker: the GPU it is pinned to, or None."""
    from ln3d_pipeline.config import cluster_settings

    if n_cases <= 0:
        return []
    asked = max(0, int(cluster_settings.LOCAL_WORKERS or 0))
    if wants_gpu:
        gpus = visible_gpus()
        if gpus:
            count = asked or len(gpus)
            slots = [gpus[i % len(gpus)] for i in range(count)]
        elif asked:
            slots = [None] * asked
        else:
            raise ExecutorError(
                "this farm's backend needs a GPU, and none is visible here "
                "(LN3DP_LOCAL_GPUS, CUDA_VISIBLE_DEVICES, nvidia-smi). On a "
                "machine without one, prepare inputs here and fold elsewhere; "
                "set LN3DP_LOCAL_WORKERS to run anyway."
            )
    else:
        count = asked or max(1, available_cpus() // max(1, int(cpus_per_task)))
        slots = [None] * count
    return slots[:n_cases]


class LocalExecutor(NoSchedulerExecutor):
    name = "local"
    description = "a pool of workers on this machine; no scheduler needed"

    def detect(self) -> bool:
        return True

    def availability(self) -> Availability:
        gpus = visible_gpus()
        gpu_text = ", ".join(gpus) if gpus else "none visible"
        return Availability(self.name, True, "always",
                            f"{available_cpus()} cores; GPUs: {gpu_text}")

    def prepare(self, farm_dir, resources, *, dependency=None) -> None:
        farm_dir = Path(farm_dir)
        with open(farm_dir / "table.dat") as handle:
            n_cases = sum(1 for line in handle if line.strip())
        # Sized now, not at submit, so a GPU backend on a machine with no
        # GPU fails before a single case is attempted.
        plan_workers(bool(resources.gpu_spec), resources.cpus_per_task, n_cases)
        (farm_dir / "OUTPUT").mkdir(parents=True, exist_ok=True)
        (farm_dir / LAUNCH_FILE).write_text(json.dumps({
            "wants_gpu": bool(resources.gpu_spec),
            "cpus_per_task": resources.cpus_per_task,
        }, indent=2) + "\n")

    def submit(self, farm_dir, n_cases) -> List[str]:
        farm_dir = Path(farm_dir)
        launch = json.loads((farm_dir / LAUNCH_FILE).read_text())
        slots = plan_workers(launch["wants_gpu"], launch["cpus_per_task"], n_cases)
        run_id = f"local-{datetime.now():%Y%m%dT%H%M%S}-{os.getpid()}"
        _Pool(farm_dir, slots, run_id, n_cases).run()
        return [run_id]


class _Pool:
    """Workers pulling case numbers from one queue until it is empty."""

    def __init__(self, farm_dir: Path, slots, run_id: str, n_cases: int):
        self.farm_dir = farm_dir
        self.slots = slots
        self.run_id = run_id
        self.n_cases = n_cases
        self.cases: "queue.Queue[int]" = queue.Queue()
        for case in range(1, n_cases + 1):
            self.cases.put(case)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.finished = 0
        self.errors: List[BaseException] = []

    def say(self, text: str) -> None:
        with self.lock:
            print(f"[local] {self.farm_dir.name}: {text}", file=sys.stderr, flush=True)

    def environment(self, worker: int, gpu: Optional[str]) -> dict:
        env = dict(os.environ)
        env["LN3DP_WORKER_ID"] = f"{self.run_id}_{worker}"
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        # Each worker's share of the cores, unless the caller already chose.
        # Left alone, every torch in the pool starts one thread per core of
        # the whole machine and they spend their time contending.
        env.setdefault("OMP_NUM_THREADS",
                       str(max(1, available_cpus() // max(1, len(self.slots)))))
        return env

    def work(self, worker: int, gpu: Optional[str]) -> None:
        env = self.environment(worker, gpu)
        log_path = self.farm_dir / "OUTPUT" / f"{env['LN3DP_WORKER_ID']}.out"
        try:
            with open(log_path, "a") as log:
                while not self.stop.is_set():
                    try:
                        case = self.cases.get_nowait()
                    except queue.Empty:
                        return
                    started = time.monotonic()
                    subprocess.run(["bash", "./single_case.sh", "table.dat", str(case)],
                                   cwd=self.farm_dir, env=env, stdout=log,
                                   stderr=subprocess.STDOUT)
                    with self.lock:
                        self.finished += 1
                        done = self.finished
                    self.say(f"case {case} finished in {time.monotonic() - started:.0f}s "
                             f"({done}/{self.n_cases})")
        except BaseException as exc:  # reported once every worker has stopped
            self.errors.append(exc)
            self.stop.set()

    def run(self) -> None:
        if not self.slots:
            return
        pinned = [g for g in self.slots if g is not None]
        self.say(f"{len(self.slots)} worker(s) for {self.n_cases} case(s)"
                 + (f", pinned to GPU {', '.join(pinned)}" if pinned else ""))
        threads = [threading.Thread(target=self.work, args=(i, gpu), daemon=True)
                   for i, gpu in enumerate(self.slots, 1)]
        for thread in threads:
            thread.start()
        try:
            while any(thread.is_alive() for thread in threads):
                for thread in threads:
                    thread.join(timeout=0.5)
        except KeyboardInterrupt:
            # The cases in flight got the same SIGINT from the terminal; stop
            # handing out new ones, let those exit, then stop the run.
            self.stop.set()
            self.say("interrupted; waiting for the cases in flight to stop")
            for thread in threads:
                thread.join()
            raise
        if self.errors:
            raise ExecutorError(f"a worker in {self.farm_dir} failed: {self.errors[0]!r}")
