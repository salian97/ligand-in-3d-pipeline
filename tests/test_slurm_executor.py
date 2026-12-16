"""
The plain Slurm executor: `sbatch --array`, with no META-Farm.

Most of these run the generated array_job.sh under bash with Slurm's
environment faked, one task at a time -- which is all Slurm itself does
with it. The striding arithmetic, the walltime guard and the exit status
are shell, and a string match cannot check shell.

    python -m unittest tests.test_slurm_executor -v
"""

import os
import subprocess
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from ln3d_pipeline import executors
from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.connectors import PREDICTORS
from ln3d_pipeline.connectors.base import FarmResources
from ln3d_pipeline.executors.base import ExecutorError
from ln3d_pipeline.executors.slurm import SCRIPT_NAME, SlurmArrayExecutor, walltime_seconds

SLURM = SlurmArrayExecutor()


class FarmFixture(unittest.TestCase):
    """A farm of N batches built by the real build_farm with the slurm
    executor, so the script under test is the one a run would submit."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        venv = self.root / "venv" / "bin"
        venv.mkdir(parents=True)
        (venv / "activate").write_text("")
        self._patches = [
            mock.patch.object(cluster_settings, "MODULES", []),
            mock.patch.object(cluster_settings, "VENV_PATH", str(self.root / "venv")),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()
        self._tmp.cleanup()

    def build(self, n_cases, *, cap=998, predictor="boltz", runtime=None):
        from ln3d_pipeline.prepare_farm import build_farm

        codes = [f"{i:04d}" for i in range(1, n_cases + 1)]
        for code in codes:
            batch = self.root / "yamls" / code
            batch.mkdir(parents=True)
            (batch / f"0_L{code}_T{code}.yaml").write_text("version: 1\n")
        farm = self.root / "farm"
        runtime = runtime or cluster_settings.RUNTIME_FARM_JOB
        with mock.patch.object(cluster_settings, "MAX_FARM_JOBS", cap), \
                mock.patch.object(cluster_settings, "RUNTIME_FARM_JOB", runtime):
            build_farm(farm, self.root / "yamls", self.root / "out",
                       predictor=PREDICTORS[predictor], executor=SLURM,
                       subdir_names=codes)
        return farm

    def stub_runner(self, farm, body='echo "$2 $SLURM_ARRAY_TASK_ID ${LN3DP_WORKER_ID:-unset}" >> ran.log'):
        (farm / "single_case.sh").write_text(f"#!/bin/bash\n{body}\n")

    def run_task(self, farm, task, extra_env=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
        env.update({"SLURM_ARRAY_JOB_ID": "77", "SLURM_ARRAY_TASK_ID": str(task)})
        env.update(extra_env or {})
        return subprocess.run(["bash", SCRIPT_NAME], cwd=farm, env=env,
                              capture_output=True, text=True, timeout=120)

    def ran(self, farm):
        log = farm / "ran.log"
        if not log.exists():
            return []
        return [line.split() for line in log.read_text().splitlines()]


class StridingTest(FarmFixture):

    def test_every_case_runs_exactly_once_when_cases_outnumber_tasks(self):
        farm = self.build(7, cap=3)
        self.stub_runner(farm)
        for task in (1, 2, 3):
            self.assertEqual(self.run_task(farm, task).returncode, 0)

        by_task = {}
        for case, task, _ in self.ran(farm):
            by_task.setdefault(task, []).append(int(case))
        self.assertEqual(by_task, {"1": [1, 4, 7], "2": [2, 5], "3": [3, 6]})

    def test_fewer_cases_than_the_cap_is_one_case_per_task(self):
        farm = self.build(2)
        self.stub_runner(farm)
        for task in (1, 2):
            self.run_task(farm, task)
        self.assertEqual(sorted(int(c) for c, _, _ in self.ran(farm)), [1, 2])
        self.assertIn("STRIDE=2", (farm / SCRIPT_NAME).read_text())

    def test_each_task_writes_its_own_status_file_through_the_real_runner(self):
        """End to end through Boltz-2's own single_case.sh, with a `boltz`
        that fails: every case must have a status line Stage C can read,
        and each task its own file."""
        from ln3d_pipeline.framework import farm_status

        farm = self.build(3, cap=2)
        stubs = self.root / "bin"
        stubs.mkdir()
        (stubs / "boltz").write_text("#!/bin/bash\nexit 1\n")
        (stubs / "boltz").chmod(0o755)
        path = f"{stubs}{os.pathsep}{os.environ['PATH']}"
        for task in (1, 2):
            self.run_task(farm, task, {"PATH": path})

        statuses = sorted(p.name for p in (farm / "STATUSES").iterdir())
        self.assertEqual(statuses, ["status.77_1", "status.77_2"])
        reasons = {r.case_id: r.reason for r in farm_status.summarize(str(farm))}
        self.assertEqual(set(reasons), {"1", "2", "3"})
        self.assertNotIn("NOT_RUN", reasons.values())

    def test_an_inherited_worker_id_is_not_used(self):
        """This executor's workers are its array tasks."""
        farm = self.build(1)
        self.stub_runner(farm)
        self.run_task(farm, 1, {"LN3DP_WORKER_ID": "leaked-from-the-shell"})
        self.assertEqual(self.ran(farm)[0][2], "unset")

    def test_by_hand_it_refuses_rather_than_starting_at_case_zero(self):
        farm = self.build(2)
        self.stub_runner(farm)
        env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
        done = subprocess.run(["bash", SCRIPT_NAME], cwd=farm, env=env,
                              capture_output=True, text=True)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("sbatch --array", done.stderr)
        self.assertEqual(self.ran(farm), [])


class ExitAndWalltimeTest(FarmFixture):

    def test_a_task_exits_0_however_its_cases_went(self):
        """Per-case outcomes are in STATUSES/. A non-zero exit here would
        trip a docking farm's afterok for no reason about structures."""
        farm = self.build(2, cap=1)
        self.stub_runner(farm, "exit 3")
        self.assertEqual(self.run_task(farm, 1).returncode, 0)

    def test_a_task_stops_starting_cases_it_cannot_finish(self):
        """With one second of walltime and a case that takes one, the
        second case would be killed mid-write; never started, it is just
        NOT_RUN, which Stage C retries."""
        farm = self.build(3, cap=1, runtime="0:00:01")
        self.stub_runner(farm, 'echo "$2" >> ran.log; sleep 1')
        started = time.monotonic()
        done = self.run_task(farm, 1)
        self.assertLess(time.monotonic() - started, 10)

        self.assertEqual(done.returncode, 0)
        self.assertEqual([c for c, in self.ran(farm)], ["1"])
        self.assertIn("leaving case 2 onward", done.stdout)

    def test_the_first_case_always_runs(self):
        """There is nothing to estimate from yet, and a task that refused
        every case would loop forever across retry rounds."""
        farm = self.build(1, cap=1, runtime="0:00:01")
        self.stub_runner(farm, 'echo "$2" >> ran.log')
        self.run_task(farm, 1)
        self.assertEqual(self.ran(farm), [["1"]])


class ScriptHeaderTest(FarmFixture):

    def _text(self, **kw):
        return (self.build(2, **kw) / SCRIPT_NAME).read_text()

    def test_a_gpu_backend_asks_for_its_gpu(self):
        self.assertIn("--gpus-per-node=", self._text())

    def test_a_cpu_backend_asks_for_no_gpu(self):
        self.assertNotIn("--gpus-per-node", self._text(predictor="haddock3"))

    def test_output_goes_somewhere_that_exists(self):
        """Slurm opens the output file before the script runs and does not
        create a missing directory."""
        farm = self.build(2)
        text = (farm / SCRIPT_NAME).read_text()
        self.assertIn(f"--output={farm.resolve()}/OUTPUT/slurm-%A_%a.out", text)
        self.assertTrue((farm / "OUTPUT").is_dir())

    def test_a_dependency_is_held_and_cancelled_if_never_met(self):
        farm = self.root / "dep"
        farm.mkdir()
        (farm / "table.dat").write_text("1 /x\n")
        SLURM.prepare(farm, PREDICTORS["haddock3"].resources(), dependency="afterok:5")
        text = (farm / SCRIPT_NAME).read_text()
        self.assertIn("#SBATCH --dependency=afterok:5", text)
        self.assertIn("#SBATCH --kill-on-invalid-dep=yes", text)


class SubmitTest(unittest.TestCase):

    def _submit(self, n_cases, stdout="5501\n", returncode=0, concurrency=0, cap=998):
        done = subprocess.CompletedProcess([], returncode, stdout, "sbatch: error: nope")
        with mock.patch("subprocess.run", return_value=done) as run, \
                mock.patch.object(cluster_settings, "ARRAY_CONCURRENCY", concurrency), \
                mock.patch.object(cluster_settings, "MAX_FARM_JOBS", cap):
            ids = SLURM.submit(Path("/farm"), n_cases)
        return ids, run

    def test_one_array_task_per_case_up_to_the_cap(self):
        ids, run = self._submit(40)
        self.assertEqual(ids, ["5501"])
        self.assertEqual(run.call_args.args[0],
                         ["sbatch", "--parsable", "--array=1-40", SCRIPT_NAME])
        self.assertEqual(run.call_args.kwargs["cwd"], Path("/farm"))

    def test_the_cap_holds(self):
        _, run = self._submit(5000, cap=998)
        self.assertIn("--array=1-998", run.call_args.args[0])

    def test_a_throttle_becomes_the_percent_suffix(self):
        _, run = self._submit(40, concurrency=8)
        self.assertIn("--array=1-40%8", run.call_args.args[0])

    def test_a_federated_cluster_suffix_is_dropped(self):
        self.assertEqual(self._submit(3, stdout="5501;nibi\n")[0], ["5501"])

    def test_a_refusal_says_what_sbatch_said(self):
        with self.assertRaises(ExecutorError) as caught:
            self._submit(3, returncode=1)
        self.assertIn("nope", str(caught.exception))


class WalltimeParsingTest(unittest.TestCase):

    def test_every_slurm_time_format(self):
        cases = {
            "30": 30 * 60,             # minutes
            "30:15": 30 * 60 + 15,     # minutes:seconds
            "2:00:00": 2 * 3600,       # hours:minutes:seconds
            "1-12": 36 * 3600,         # days-hours
            "1-02:30": 26 * 3600 + 30 * 60,
            "0-00:10:05": 605,
        }
        for text, seconds in cases.items():
            with self.subTest(text=text):
                self.assertEqual(walltime_seconds(text), seconds)

    def test_the_committed_runtimes_parse(self):
        for name in ("RUNTIME_FARM_JOB", "HADDOCK3_RUNTIME", "ALPHAFOLD2_RUNTIME"):
            with self.subTest(setting=name):
                self.assertGreater(walltime_seconds(getattr(cluster_settings, name)), 0)


class SelectionTest(unittest.TestCase):

    def test_auto_picks_plain_slurm_where_there_is_no_meta_farm(self):
        env = {k: v for k, v in os.environ.items() if k != "LMOD_CMD"}
        which = lambda name: "/usr/bin/sbatch" if name == "sbatch" else None
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("shutil.which", side_effect=which):
            self.assertEqual(executors.resolve("auto").name, "slurm")

    def test_meta_farm_still_wins_where_it_exists(self):
        with mock.patch("shutil.which", return_value="/x/found"):
            self.assertEqual(executors.resolve("auto").name, "metafarm")


class MetaFarmSharesTheCapTest(unittest.TestCase):
    """The limit is Slurm's, so one setting governs both Slurm executors."""

    def test_njobs_max_and_the_metajob_count_follow_the_setting(self):
        from ln3d_pipeline.executors.metafarm import MetaFarmExecutor

        with TemporaryDirectory() as tmp, \
                mock.patch.object(cluster_settings, "MAX_FARM_JOBS", 250):
            MetaFarmExecutor().prepare(Path(tmp), PREDICTORS["boltz"].resources())
            self.assertIn("NJOBS_MAX=250", (Path(tmp) / "config.h").read_text())
            done = subprocess.CompletedProcess([], 0, "Submitted batch job 9\n", "")
            with mock.patch("subprocess.run", return_value=done) as run:
                MetaFarmExecutor().submit(Path(tmp), 4000)
        self.assertEqual(run.call_args.args[0], ["submit.run", "250"])


if __name__ == "__main__":
    unittest.main()
