"""
The parallel executor: GNU Parallel, or `xargs -P`, keeping N cases running.

Both fan-out paths are run for real -- xargs everywhere, GNU Parallel where
it is installed (CI's runner does not have it) -- because the property that
matters is a shell one: each running case holds its own slot, so no two
cases share a GPU or append to one worker's files.

    python -m unittest tests.test_parallel_executor -v
"""

import contextlib
import io
import json
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from ln3d_pipeline import executors
from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.connectors import PREDICTORS
from ln3d_pipeline.connectors.base import FarmResources
from ln3d_pipeline.executors.base import ExecutorError
from ln3d_pipeline.executors.parallel import WRAPPER, ParallelExecutor, gnu_parallel

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_BOLTZ = REPO_ROOT / "tests" / "fixtures" / "fake_boltz"
PARALLEL = ParallelExecutor()
GPU = FarmResources(cpus_per_task=4, mem="8G", runtime="1:00:00", gpu_spec="h100:1")
HAVE_GNU_PARALLEL = gnu_parallel() is not None


class DetectionTest(unittest.TestCase):

    def _gnu(self, version_output):
        done = subprocess.CompletedProcess([], 0, version_output, "")
        with mock.patch("shutil.which", return_value="/usr/bin/parallel"), \
                mock.patch("subprocess.run", return_value=done):
            return gnu_parallel()

    def test_gnu_parallel_is_recognised(self):
        self.assertEqual(self._gnu("GNU parallel 20230522\nCopyright ..."), "/usr/bin/parallel")

    def test_moreutils_parallel_is_not_mistaken_for_it(self):
        """Same name, different program, incompatible arguments."""
        self.assertIsNone(self._gnu("parallel [OPTIONS] command -- arguments\n"))

    def test_auto_never_picks_it(self):
        """Where it works, local does the same job with nothing to install."""
        self.assertNotIn("parallel", executors.AUTO_ORDER)
        env = {k: v for k, v in os.environ.items() if k != "LMOD_CMD"}
        which = lambda name: f"/usr/bin/{name}" if name in ("xargs", "flock") else None
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("shutil.which", side_effect=which):
            self.assertEqual(executors.resolve("auto").name, "local")

    def test_it_can_be_named(self):
        self.assertIs(executors.resolve("parallel"), executors.EXECUTORS["parallel"])
        self.assertFalse(PARALLEL.has_scheduler)


class FanOutFixture(unittest.TestCase):
    TOOL = "xargs"

    def setUp(self):
        if self.TOOL == "gnu" and not HAVE_GNU_PARALLEL:
            self.skipTest("GNU parallel is not installed here")
        self._tmp = TemporaryDirectory()
        self.farm = Path(self._tmp.name) / "farm"
        self.farm.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def make_farm(self, n_cases, runner_body):
        (self.farm / "table.dat").write_text(
            "".join(f"{i} /batches/{i:04d}\n" for i in range(1, n_cases + 1)))
        (self.farm / "single_case.sh").write_text(f"#!/bin/bash\n{runner_body}\n")

    def tool(self):
        """The fan-out tool to force. Asserted rather than assumed, so a GNU
        Parallel test can never quietly run through xargs instead -- which
        is exactly what happened while another test was clobbering PATH."""
        if self.TOOL != "gnu":
            return None
        found = gnu_parallel()
        self.assertIsNotNone(found, "GNU parallel was found at import but not now")
        return found

    def run_farm(self, n_cases, resources=GPU, gpus="0,1", workers=0):
        tool = self.tool()
        with mock.patch.object(cluster_settings, "LOCAL_GPUS", gpus), \
                mock.patch.object(cluster_settings, "LOCAL_WORKERS", workers), \
                mock.patch("ln3d_pipeline.executors.parallel.gnu_parallel", return_value=tool), \
                contextlib.redirect_stderr(io.StringIO()):
            PARALLEL.prepare(self.farm, resources)
            return PARALLEL.submit(self.farm, n_cases)

    def log(self):
        return [line.split() for line in (self.farm / "ran.log").read_text().splitlines()]


class XargsFanOutTest(FanOutFixture):
    TOOL = "xargs"
    TIMED = ('echo "$2 $LN3DP_WORKER_ID ${CUDA_VISIBLE_DEVICES:-none} start `date +%s.%N`" >> ran.log; '
             'sleep 0.5; '
             'echo "$2 $LN3DP_WORKER_ID ${CUDA_VISIBLE_DEVICES:-none} end `date +%s.%N`" >> ran.log')

    def test_every_case_runs_once_each_in_a_slot_with_its_own_gpu(self):
        self.make_farm(6, self.TIMED)
        ids = self.run_farm(6)

        rows = self.log()
        self.assertEqual(sorted(int(r[0]) for r in rows if r[3] == "start"), list(range(1, 7)))
        gpu_of = {}
        for _, worker, gpu, _, _ in rows:
            gpu_of.setdefault(worker, set()).add(gpu)
        self.assertEqual(sorted(gpu_of), [f"{ids[0]}_1", f"{ids[0]}_2"])
        self.assertEqual(sorted(g for gs in gpu_of.values() for g in gs), ["0", "1"],
                         "each slot keeps one GPU, and the two slots differ")

    #: Each case claims its worker's marker for as long as it runs. `mkdir`
    #: is atomic and fails if the directory exists, so a second case in the
    #: same slot at the same moment cannot miss the first -- no clock is
    #: involved, which matters: comparing `date` stamps flaked once on WSL2
    #: when the clock stepped backwards between two of them.
    CLAIMS = ('if mkdir "busy.$LN3DP_WORKER_ID" 2>/dev/null; then '
              'echo "$2 $LN3DP_WORKER_ID claimed" >> ran.log; sleep 0.5; '
              'rmdir "busy.$LN3DP_WORKER_ID"; '
              'else echo "$2 $LN3DP_WORKER_ID OVERLAP" >> ran.log; fi')

    def test_a_slot_never_holds_two_cases_at_once(self):
        """The whole reason for the lock: two cases on one card both run
        out of its memory, and two cases in one worker's files interleave."""
        self.make_farm(6, self.CLAIMS)
        self.run_farm(6)

        rows = self.log()
        self.assertEqual(sorted(int(r[0]) for r in rows), list(range(1, 7)))
        overlaps = [r for r in rows if r[2] == "OVERLAP"]
        self.assertEqual(overlaps, [], "a slot held two cases at once")
        self.assertEqual(len({r[1] for r in rows}), 2, "both slots were used")

    def test_a_case_exiting_255_does_not_stop_the_rest(self):
        """xargs stops altogether when a command exits 255. The wrapper
        exits 0 whatever the case did; its outcome is in STATUSES/."""
        self.make_farm(4, 'echo "$2" >> ran.log; [ "$2" != 1 ] || exit 255')
        self.run_farm(4, workers=1, gpus="0")
        self.assertEqual(sorted(int(r[0]) for r in self.log()), [1, 2, 3, 4])

    def test_the_slot_locks_are_removed_afterwards(self):
        self.make_farm(2, 'echo "$2 $LN3DP_PARALLEL_SLOTS" >> ran.log')
        self.run_farm(2)
        slots_dir = self.log()[0][1]
        self.assertFalse(Path(slots_dir).exists())

    def test_it_runs_the_real_boltz_runner(self):
        """Through Boltz-2's own single_case.sh with the stand-in boltz:
        every batch consolidated and reported OK, by one file per slot."""
        from ln3d_pipeline.framework import farm_status
        from ln3d_pipeline.prepare_farm import build_farm

        root = Path(self._tmp.name)
        codes = ["0001", "0002", "0003"]
        for code in codes:
            batch = root / "yamls" / code
            batch.mkdir(parents=True)
            (batch / f"0_L{code}_T{code}.yaml").write_text("version: 1\n")
        farm = root / "boltz_farm"
        path = os.pathsep.join([str(FAKE_BOLTZ), os.path.dirname(os.sys.executable),
                                os.environ["PATH"]])
        tool = self.tool()
        with mock.patch.object(cluster_settings, "LOCAL_GPUS", "none"), \
                mock.patch.object(cluster_settings, "LOCAL_WORKERS", 2), \
                mock.patch("ln3d_pipeline.executors.parallel.gnu_parallel", return_value=tool), \
                mock.patch.dict(os.environ, {"PATH": path}), \
                contextlib.redirect_stderr(io.StringIO()):
            n = build_farm(farm, root / "yamls", root / "out", predictor=PREDICTORS["boltz"],
                           executor=PARALLEL, subdir_names=codes)
            PARALLEL.submit(farm, n)

        reasons = {r.case_id: r.reason for r in farm_status.summarize(str(farm))}
        self.assertEqual(reasons, {"1": "OK", "2": "OK", "3": "OK"})
        results = list((farm / "RESULTS").glob("results.parallel-*.csv"))
        self.assertTrue(1 <= len(results) <= 2, results)


class GnuParallelFanOutTest(XargsFanOutTest):
    """Every test above again, through GNU Parallel."""
    TOOL = "gnu"

    def test_it_leaves_a_joblog(self):
        self.make_farm(3, 'true')
        self.run_farm(3)
        joblog = (self.farm / "MISC" / "parallel.joblog").read_text().splitlines()
        self.assertEqual(len(joblog), 1 + 3, "a header and one line per case")


class PrepareTest(FanOutFixture):

    def test_a_gpu_backend_with_no_gpu_writes_no_wrapper(self):
        self.make_farm(2, "true")
        with self.assertRaises(ExecutorError):
            self.run_farm(2, gpus="none")
        self.assertFalse((self.farm / WRAPPER).exists())

    def test_the_slots_are_recorded_beside_the_wrapper(self):
        self.make_farm(5, "true")
        with mock.patch.object(cluster_settings, "LOCAL_GPUS", "0,1,2"), \
                mock.patch.object(cluster_settings, "LOCAL_WORKERS", 0):
            PARALLEL.prepare(self.farm, GPU)
        launch = json.loads((self.farm / "local_farm.json").read_text())
        self.assertEqual(launch["slots"], ["0", "1", "2"])
        self.assertIn('SLOT_GPUS=("0" "1" "2")', (self.farm / WRAPPER).read_text())


if __name__ == "__main__":
    unittest.main()
