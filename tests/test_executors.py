"""
Executors: how a farm's cases are run, separately from which tool runs them.

    python -m unittest tests.test_executors -v
"""

import json
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from ln3d_pipeline import executors
from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.connectors.base import FarmResources
from ln3d_pipeline.executors.base import Executor, ExecutorError, SchedulerExecutor


class RecordingExecutor(Executor):
    """Stands in for any executor, recording what the pipeline asks of it."""

    name = "recording"
    has_scheduler = True

    def __init__(self):
        self.prepared, self.submitted, self.chained = [], [], []

    def detect(self):
        return True

    def prepare(self, farm_dir, resources, *, dependency=None):
        self.prepared.append((Path(farm_dir), resources, dependency))

    def submit(self, farm_dir, n_cases):
        self.submitted.append((Path(farm_dir), n_cases))
        return [f"job{len(self.submitted)}"]

    def chain(self, script, args, *, after=None, dependency_type="afterany",
              sbatch_overrides=None):
        self.chained.append((Path(script).name, list(args), list(after or [])))
        return "chained"


class SelectionTest(unittest.TestCase):

    def test_an_executor_is_found_by_name(self):
        self.assertEqual(executors.resolve("metafarm").name, "metafarm")

    def test_an_unknown_name_says_what_is_known(self):
        """A typo must not quietly fall back to something else -- the run
        would go somewhere nobody chose."""
        with self.assertRaises(ExecutorError) as caught:
            executors.resolve("metafram")
        self.assertIn("metafarm", str(caught.exception))
        self.assertIn("auto", str(caught.exception))

    def test_the_setting_is_read_when_no_name_is_given(self):
        with mock.patch.object(cluster_settings, "EXECUTOR", "metafarm"):
            self.assertEqual(executors.resolve().name, "metafarm")

    def test_auto_takes_the_first_usable_executor_in_the_stated_order(self):
        unusable, usable = RecordingExecutor(), RecordingExecutor()
        unusable.name, usable.name = "first", "second"
        unusable.detect = lambda: False
        with mock.patch.dict(executors.EXECUTORS, {"first": unusable, "second": usable}), \
                mock.patch.object(executors, "AUTO_ORDER", ("first", "second")):
            self.assertIs(executors.resolve("auto"), usable)

    def test_auto_with_nothing_usable_is_an_error_not_a_guess(self):
        nothing = RecordingExecutor()
        nothing.detect = lambda: False
        with mock.patch.dict(executors.EXECUTORS, {"nothing": nothing}), \
                mock.patch.object(executors, "AUTO_ORDER", ("nothing",)):
            with self.assertRaises(ExecutorError) as caught:
                executors.resolve("auto")
        self.assertIn("ln3dp-doctor", str(caught.exception))

    def test_every_executor_in_the_auto_order_is_registered(self):
        for name in executors.AUTO_ORDER:
            self.assertIn(name, executors.EXECUTORS)


class MetaFarmDetectionTest(unittest.TestCase):
    """META-Farm is a module, loaded by every stage before it runs. Asking
    only "is submit.run on PATH right now" would pick a different executor
    in a login shell than in the job that actually runs Stage B."""

    def _detect(self, *, on_path, lmod, modules):
        from ln3d_pipeline.executors.metafarm import MetaFarmExecutor

        env = {k: v for k, v in os.environ.items() if k != "LMOD_CMD"}
        if lmod:
            env["LMOD_CMD"] = "/usr/share/lmod/lmod/libexec/lmod"
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("shutil.which", return_value="/x/submit.run" if on_path else None), \
                mock.patch.object(cluster_settings, "MODULES", modules):
            return MetaFarmExecutor().detect()

    def test_on_path_is_enough(self):
        self.assertTrue(self._detect(on_path=True, lmod=False, modules=[]))

    def test_a_module_every_stage_loads_counts(self):
        self.assertTrue(self._detect(on_path=False, lmod=True,
                                     modules=["python/3.11.5", "meta-farm"]))

    def test_the_module_list_means_nothing_without_lmod(self):
        """The committed MODULES names meta-farm. On a laptop with no module
        system that is a setting nobody changed, not a META-Farm install."""
        self.assertFalse(self._detect(on_path=False, lmod=False,
                                      modules=["meta-farm"]))

    def test_lmod_without_meta_farm_in_the_list_does_not_count(self):
        self.assertFalse(self._detect(on_path=False, lmod=True,
                                      modules=["python/3.11.5"]))


class StateRecordsTheExecutorTest(unittest.TestCase):

    def test_a_new_run_records_it(self):
        from ln3d_pipeline import orchestration_state as state_mod

        with TemporaryDirectory() as tmp:
            state_mod.init(Path(tmp), run_id="r", max_rounds=3, executor="metafarm")
            state = state_mod.load(Path(tmp))
        self.assertEqual(state["executor"], "metafarm")
        self.assertEqual(state_mod.executor_name(state), "metafarm")

    def test_a_run_from_before_executors_was_a_meta_farm_run(self):
        from ln3d_pipeline import orchestration_state as state_mod

        self.assertEqual(state_mod.executor_name({"rounds": []}), "metafarm")


class OrchestrateUsesTheRunsExecutorTest(unittest.TestCase):
    """Stage C goes through whatever executor the run recorded -- never the
    setting, which may have changed since Stage B, and never `auto`, which
    may resolve differently on the node Stage C landed on."""

    def setUp(self):
        from ln3d_pipeline import orchestration_state as state_mod

        self._tmp = TemporaryDirectory()
        self.run_dir = Path(self._tmp.name) / "run"
        batch = self.run_dir / "yamls" / "0000"
        batch.mkdir(parents=True)
        (batch / "0_DB00001_P00001.yaml").write_text("version: 1\n")
        (self.run_dir / "subdirectory_key.csv").write_text(
            "subdir_code,target_id,backend\n0000,P00001,boltz\n")
        self.farm = self.run_dir / "round_1" / "boltz2_farm"
        (self.farm / "STATUSES").mkdir(parents=True)
        (self.farm / "table.dat").write_text(f"1 {batch}\n")

        self.recorder = RecordingExecutor()
        self.state_mod = state_mod
        state = state_mod.init(self.run_dir, run_id="run", max_rounds=3,
                               executor="recording")
        state_mod.append_round(self.run_dir, state, round_num=1,
                               farm_dirs=[self.farm], job_ids=["1"], n_cases=1)

    def tearDown(self):
        self._tmp.cleanup()

    def _orchestrate(self, round_num=1):
        from ln3d_pipeline import orchestrate

        with mock.patch.dict(executors.EXECUTORS, {"recording": self.recorder}), \
                mock.patch.object(cluster_settings, "EXECUTOR", "metafarm"), \
                mock.patch("builtins.print"):
            orchestrate.run(self.run_dir, round_num, 3)

    def test_a_finished_round_chains_stage_d_through_it(self):
        (self.farm / "STATUSES" / "status.1_1").write_text("1 0 OK\n")
        self._orchestrate()
        self.assertEqual(self.recorder.submitted, [])
        self.assertEqual([c[0] for c in self.recorder.chained],
                         ["stage_d_consolidate.sh"])

    def test_a_retry_round_is_built_submitted_and_chained_through_it(self):
        (self.farm / "STATUSES" / "status.1_1").write_text("1 1 UNKNOWN\n")
        self._orchestrate()

        self.assertEqual(len(self.recorder.prepared), 1)
        farm_dir, _, _ = self.recorder.prepared[0]
        self.assertEqual(farm_dir.parent.name, "round_2")
        self.assertEqual(len(self.recorder.submitted), 1)

        script, args, after = self.recorder.chained[-1]
        self.assertEqual(script, "stage_c_orchestrate.sh")
        self.assertIn("2", args)
        self.assertEqual(after, ["job1"], "held behind the retry farm it just submitted")


class SchedulerExecutorTest(unittest.TestCase):

    def test_chain_is_an_sbatch_held_behind_the_farm(self):
        from ln3d_pipeline.executors import base

        with mock.patch.object(base, "submit_sbatch", return_value="77") as submit:
            job = SchedulerExecutor().chain(
                Path("slurm/stage_c_orchestrate.sh"), ["--run-dir", "/r"],
                after=["11", "12"], sbatch_overrides=["-t", "0:10:00"])
        self.assertEqual(job, "77")
        kwargs = submit.call_args.kwargs
        self.assertEqual(kwargs["dependency_job_ids"], ["11", "12"])
        self.assertEqual(kwargs["dependency_type"], "afterany",
                         "a farm that hits its walltime still has statuses worth reading")

    def _poll(self, returncode, stdout="", stderr=""):
        done = subprocess.CompletedProcess([], returncode, stdout, stderr)
        with mock.patch("subprocess.run", return_value=done) as run:
            return SchedulerExecutor().poll(["5501"]), run

    def test_poll_says_finished_when_squeue_lists_nothing(self):
        finished, run = self._poll(0, "")
        self.assertTrue(finished)
        self.assertIn("--jobs=5501", run.call_args.args[0])

    def test_poll_says_running_while_squeue_lists_it(self):
        self.assertFalse(self._poll(0, "5501_[3-9]\n")[0])

    def test_a_job_aged_out_of_squeue_is_finished(self):
        self.assertTrue(self._poll(1, stderr="slurm_load_jobs error: Invalid job id specified")[0])

    def test_any_other_squeue_failure_is_raised_not_read_as_finished(self):
        """"Could not ask" is not "done" -- reading it that way would chain
        the next stage onto a farm that is still running."""
        with self.assertRaises(ExecutorError):
            self._poll(1, stderr="slurm_load_jobs error: Socket timed out")

    def test_cancel_scancels_every_job(self):
        with mock.patch("subprocess.run") as run:
            SchedulerExecutor().cancel(["11", "12"])
        self.assertEqual(run.call_args.args[0], ["scancel", "11", "12"])

    def test_cancelling_nothing_runs_nothing(self):
        with mock.patch("subprocess.run") as run:
            SchedulerExecutor().cancel([])
        run.assert_not_called()


class StageBRecordsTheExecutorTest(unittest.TestCase):

    def test_stage_b_resolves_once_and_writes_it_into_the_state(self):
        import sys
        from ln3d_pipeline import prepare_farm

        recorder = RecordingExecutor()
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            batch = run_dir / "yamls" / "0001"
            batch.mkdir(parents=True)
            (batch / "0_DB00001_P00533.yaml").write_text("version: 1\n")
            (run_dir / "subdirectory_key.csv").write_text(
                "subdir_code,target_id,backend\n0001,P00533,boltz\n")
            argv = ["prepare_farm", "--run-dir", str(run_dir), "--max-rounds", "4"]
            printed = []
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.dict(executors.EXECUTORS, {"recording": recorder}), \
                    mock.patch.object(cluster_settings, "EXECUTOR", "recording"), \
                    mock.patch("builtins.print", side_effect=printed.append):
                prepare_farm.main()
            state = json.loads((run_dir / "orchestration_state.json").read_text())

        self.assertEqual(state["executor"], "recording")
        self.assertEqual(json.loads(printed[-1])["executor"], "recording")
        self.assertEqual(len(recorder.prepared), 1)
        self.assertEqual(recorder.submitted[0][1], 1)

    def test_an_unusable_executor_stops_stage_b_before_anything_is_built(self):
        import sys
        from ln3d_pipeline import prepare_farm

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            argv = ["prepare_farm", "--run-dir", str(run_dir), "--max-rounds", "4"]
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(cluster_settings, "EXECUTOR", "nonsense"):
                with self.assertRaises(SystemExit) as caught:
                    prepare_farm.main()
            self.assertIn("nonsense", str(caught.exception))
            self.assertFalse((run_dir / "round_1").exists())


class JobHeaderTest(unittest.TestCase):

    def test_extra_directives_stay_inside_the_sbatch_block(self):
        """Slurm stops reading #SBATCH at the first command."""
        from ln3d_pipeline.executors.base import job_header

        text = job_header(FarmResources(2, "8G", "1:00:00", None),
                          directives=["--array=1-4"])
        lines = text.splitlines()
        array_at = next(i for i, l in enumerate(lines) if "--array" in l)
        first_command = next(i for i, l in enumerate(lines)
                             if l.strip() and not l.startswith("#"))
        self.assertLess(array_at, first_command)


if __name__ == "__main__":
    unittest.main()
