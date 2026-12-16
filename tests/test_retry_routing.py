"""
A retried batch goes back to the backend it came from.

Stage C used to build every retry round as a Boltz-2 farm writing into
boltz_output, whichever backend the failed batch belonged to. A HADDOCK3
batch killed by walltime was re-run in round 2 by `boltz predict`; an
AlphaFold2 protein complex could be "retried" into a Boltz-2 structure and
reported as SUCCESS. Present since HADDOCK3 and AlphaFold2 got runners, and
invisible because the retry machinery is otherwise backend-agnostic: it
classified those batches correctly and then handed them to the wrong tool.

    python -m unittest tests.test_retry_routing -v
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from ln3d_pipeline import executors
from ln3d_pipeline import orchestration_state as state_mod
from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.connectors import PREDICTORS
from ln3d_pipeline.connectors.base import scale_mem
from ln3d_pipeline.executors.base import Executor


class Recorder(Executor):
    name = "recorder"

    def __init__(self):
        self.prepared = []   # (farm name, resources, dependency), in order
        self.chained = []

    def detect(self):
        return True

    def prepare(self, farm_dir, resources, *, dependency=None):
        self.prepared.append((Path(farm_dir).name, resources, dependency))

    def submit(self, farm_dir, n_cases):
        return [f"id-{Path(farm_dir).name}"]

    def chain(self, script, args, *, after=None, dependency_type="afterany",
              sbatch_overrides=None):
        self.chained.append((Path(script).name, list(after or [])))
        return "c"


class RetryRoutingTest(unittest.TestCase):
    """Round 1 of a run with batches from several backends, each with a
    status line, then Stage C."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.run_dir = Path(self._tmp.name) / "run"
        self.recorder = Recorder()

    def tearDown(self):
        self._tmp.cleanup()

    def _round_1(self, batches):
        """batches: [(code, backend, reason)]. One round-1 farm per backend,
        named as Stage B names them."""
        key = ["subdir_code,target_id,backend"]
        farms = {}
        for code, backend, reason in batches:
            batch = self.run_dir / "yamls" / code
            batch.mkdir(parents=True)
            (batch / f"0_L{code}_T{code}.yaml").write_text("version: 1\n")
            key.append(f"{code},T{code},{backend}")
            farms.setdefault(backend, []).append((batch, reason))
        (self.run_dir / "subdirectory_key.csv").write_text("\n".join(key) + "\n")

        farm_dirs = []
        for backend, rows in farms.items():
            farm = self.run_dir / "round_1" / PREDICTORS[backend].farm_prefix
            (farm / "STATUSES").mkdir(parents=True)
            (farm / "table.dat").write_text(
                "".join(f"{i} {batch}\n" for i, (batch, _) in enumerate(rows, 1)))
            (farm / "STATUSES" / "status.9_1").write_text(
                "".join(f"{i} {0 if r == 'OK' else 1} {r}\n"
                        for i, (_, r) in enumerate(rows, 1)))
            farm_dirs.append(farm)
        state = state_mod.init(self.run_dir, run_id="run", max_rounds=4,
                               executor="recorder")
        state_mod.append_round(self.run_dir, state, round_num=1,
                               farm_dirs=farm_dirs, job_ids=["9"],
                               n_cases=len(batches))

    def _stage_c(self, round_num=1):
        from ln3d_pipeline import orchestrate

        with mock.patch.dict(executors.EXECUTORS, {"recorder": self.recorder}), \
                mock.patch("builtins.print"):
            orchestrate.run(self.run_dir, round_num, 4)

    def _prepared(self):
        return {name: (res, dep) for name, res, dep in self.recorder.prepared}

    def _script(self, farm):
        return (self.run_dir / "round_2" / farm / "single_case.sh").read_text()

    def test_a_haddock3_batch_is_retried_by_haddock3(self):
        """The reproduction, inverted: this exact input used to produce
        round_2/boltz2_farm_standard running `boltz predict`."""
        self._round_1([("0007", "haddock3", "TIMEOUT_OR_KILLED")])
        self._stage_c()

        self.assertEqual(list(self._prepared()), ["haddock3_farm_standard"])
        script = self._script("haddock3_farm_standard")
        self.assertIn("haddock3_runner.py", script)
        self.assertNotIn("boltz predict", script)
        self.assertIn(str(self.run_dir / "haddock3_output"), script)
        self.assertNotIn("boltz_output", script)

    def test_it_asks_for_haddock3s_resources_not_boltz_2s(self):
        """No GPU, and its own memory: the old retry passed Boltz-2's
        MEM_PER_TASK to every farm, a CPU docking batch included."""
        self._round_1([("0007", "haddock3", "UNKNOWN")])
        self._stage_c()
        resources, _ = self._prepared()["haddock3_farm_standard"]
        self.assertEqual(resources, PREDICTORS["haddock3"].resources())
        self.assertIsNone(resources.gpu_spec)

    def test_an_alphafold2_oom_gets_alphafold2s_bumped_memory(self):
        self._round_1([("0003", "alphafold2", "OOM")])
        self._stage_c()

        farm = f"{PREDICTORS['alphafold2'].farm_prefix}_oom_retry"
        self.assertEqual(list(self._prepared()), [farm])
        resources, _ = self._prepared()[farm]
        af2 = PREDICTORS["alphafold2"].resources()
        self.assertEqual(resources.mem, scale_mem(af2.mem, 1.5))
        self.assertNotEqual(resources.mem, cluster_settings.MEM_PER_TASK_OOM_RETRY)
        self.assertEqual(resources.gpu_spec, af2.gpu_spec)
        self.assertNotIn("boltz predict", self._script(farm))

    def test_boltz_2_retries_are_what_they_always_were(self):
        self._round_1([("0001", "boltz", "UNKNOWN"), ("0002", "boltz", "OOM")])
        self._stage_c()

        prepared = self._prepared()
        self.assertEqual(sorted(prepared),
                         ["boltz2_farm_oom_retry", "boltz2_farm_standard"])
        self.assertEqual(prepared["boltz2_farm_standard"][0].mem,
                         cluster_settings.MEM_PER_TASK)
        self.assertEqual(prepared["boltz2_farm_oom_retry"][0].mem,
                         cluster_settings.MEM_PER_TASK_OOM_RETRY)
        self.assertIn(str(self.run_dir / "boltz_output"),
                      self._script("boltz2_farm_standard"))

    def test_docking_retries_wait_for_the_structure_retries_of_the_same_round(self):
        """The rule Stage B applies to round 1, applied to every round. A
        docking case whose structure is itself being re-folded this round
        would otherwise dock coordinates that do not exist yet."""
        self._round_1([("0007", "haddock3", "NOT_RUN"),
                       ("0001", "boltz", "UNKNOWN")])
        self._stage_c()

        names = [name for name, _, _ in self.recorder.prepared]
        self.assertLess(names.index("boltz2_farm_standard"),
                        names.index("haddock3_farm_standard"))
        _, dependency = self._prepared()["haddock3_farm_standard"]
        self.assertEqual(dependency, "afterok:id-boltz2_farm_standard")
        self.assertIsNone(self._prepared()["boltz2_farm_standard"][1])

    def test_docking_retried_alone_waits_for_nothing(self):
        """The structures it needs were written in an earlier round."""
        self._round_1([("0007", "haddock3", "NOT_RUN"), ("0001", "boltz", "OK")])
        self._stage_c()
        self.assertIsNone(self._prepared()["haddock3_farm_standard"][1])

    def test_stage_c_waits_for_every_farm_of_the_round(self):
        self._round_1([("0007", "haddock3", "NOT_RUN"),
                       ("0001", "boltz", "UNKNOWN")])
        self._stage_c()
        script, after = self.recorder.chained[-1]
        self.assertEqual(script, "stage_c_orchestrate.sh")
        self.assertEqual(sorted(after), ["id-boltz2_farm_standard",
                                         "id-haddock3_farm_standard"])

    def test_a_second_oom_in_another_backend_is_still_permanent(self):
        """The one-bump rule keys on the retry directory, so it has to keep
        working when the directory belongs to a farm that is not Boltz-2's."""
        self._round_1([("0003", "alphafold2", "OOM")])
        self._stage_c()

        state = state_mod.load(self.run_dir)
        farm = Path(state["rounds"][1]["farm_dirs"][0])
        (farm / "STATUSES").mkdir(parents=True, exist_ok=True)
        (farm / "STATUSES" / "status.10_1").write_text("1 1 OOM\n")
        self._stage_c(round_num=2)

        fails = state_mod.load(self.run_dir)["permanent_fails"]
        self.assertEqual([f["status"] for f in fails], ["PERMANENT_FAIL_OOM"])

    def test_a_batch_the_key_does_not_list_is_an_error_not_a_guess(self):
        self._round_1([("0007", "haddock3", "UNKNOWN")])
        (self.run_dir / "subdirectory_key.csv").write_text(
            "subdir_code,target_id,backend\n")
        with self.assertRaises(RuntimeError) as caught:
            self._stage_c()
        self.assertIn("0007", str(caught.exception))
        self.assertFalse((self.run_dir / "round_2" / "boltz2_farm_standard").exists())


class OomRetryMemoryTest(unittest.TestCase):

    def test_every_backend_bumps_from_its_own_request(self):
        for name in ("alphafold2", "haddock3"):
            with self.subTest(backend=name):
                predictor = PREDICTORS[name]
                self.assertEqual(predictor.oom_retry_mem(),
                                 scale_mem(predictor.resources().mem, 1.5))

    def test_boltz_2_keeps_its_own_setting(self):
        with mock.patch.object(cluster_settings, "MEM_PER_TASK_OOM_RETRY", "400G"):
            self.assertEqual(PREDICTORS["boltz"].oom_retry_mem(), "400G")

    def test_the_committed_ratio_is_the_default_ratio(self):
        """So a deployment that never set MEM_PER_TASK_OOM_RETRY bumps Boltz-2
        by the same factor as everything else."""
        self.assertEqual(scale_mem("250G", 1.5), "375G")


class ScaleMemTest(unittest.TestCase):

    def test_whole_gigabytes_stay_in_gigabytes(self):
        self.assertEqual(scale_mem("64G", 1.5), "96G")
        self.assertEqual(scale_mem("32g", 1.5), "48G")

    def test_a_fraction_is_written_in_megabytes_not_as_a_decimal(self):
        """`--mem=1.5G` is a submission error."""
        self.assertEqual(scale_mem("1G", 1.5), "1536M")
        self.assertEqual(scale_mem("1T", 1.5), "1536G")

    def test_no_suffix_means_megabytes(self):
        self.assertEqual(scale_mem("1000", 1.5), "1500M")

    def test_it_rounds_up(self):
        self.assertEqual(scale_mem("3M", 1.5), "5M")

    def test_nonsense_is_refused(self):
        with self.assertRaises(ValueError):
            scale_mem("lots", 1.5)


if __name__ == "__main__":
    unittest.main()
