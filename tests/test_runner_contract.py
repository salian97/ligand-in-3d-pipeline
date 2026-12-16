"""
Every backend's runner names its output files the same way, on any executor.

A runner appends to `STATUSES/status.$METAJOB_ID` and
`RESULTS/results.$METAJOB_ID.csv`. One file per *concurrent worker* is the
whole design: two processes appending to one CSV interleave their rows, and
a status line torn in half is a case Stage C cannot classify.

Under Slurm the worker is the array task, so `$METAJOB_ID` was
`${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}` -- and with no scheduler both
are empty, so every worker on a workstation would have written to
`status._` at once. An executor with no scheduler now names its workers
through `LN3DP_WORKER_ID`, and Slurm runs expand exactly as they did.

These run the generated scripts rather than reading them, because the
failure being guarded against is a shell expansion, and a string match
cannot tell `${A:-${B}_${C}}` from a typo of it.

    python -m unittest tests.test_runner_contract -v
"""

import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline.connectors import PREDICTORS


def _runnable_predictors():
    return sorted(name for name, p in PREDICTORS.items() if p.runner_implemented)


class RunnerWorkerIdTest(unittest.TestCase):
    """Run each backend's single_case.sh on one batch, and see where the
    status line lands.

    The batch fails, deliberately and quickly: `boltz` is a stub that exits
    1, and the other backends' virtualenvs do not exist here. Failing is
    fine -- a failed case still writes its status line, and the status line
    is what this is about.
    """

    def _run(self, backend, env_extra):
        tmp = Path(self._tmp.name) / backend / str(len(os.listdir(self._tmp.name)))
        farm = tmp / "farm"
        batch = tmp / "yamls" / "0000"
        batch.mkdir(parents=True)
        (batch / "0_L1_T1.yaml").write_text("version: 1\nsequences: []\n")
        farm.mkdir(parents=True)
        (farm / "table.dat").write_text(f"1 {batch}\n")

        PREDICTORS[backend].write_runner(
            farm, tmp / "out",
            quota_guard_threshold_pct=None, output_format="files",
            materialize_run_dir=None,
        )

        stub_bin = tmp / "bin"
        stub_bin.mkdir()
        boltz = stub_bin / "boltz"
        boltz.write_text("#!/bin/bash\necho 'stub boltz: refusing' >&2\nexit 1\n")
        boltz.chmod(0o755)

        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("SLURM_", "LN3DP_WORKER"))}
        env["PATH"] = f"{stub_bin}{os.pathsep}{env.get('PATH', '')}"
        env.update(env_extra)
        subprocess.run(["bash", "single_case.sh", "table.dat", "1"], cwd=farm,
                       env=env, capture_output=True, text=True, timeout=120)
        return farm

    def setUp(self):
        self._tmp = TemporaryDirectory()

    def tearDown(self):
        self._tmp.cleanup()

    def test_every_runner_is_checked(self):
        """A backend added later is covered without anyone remembering to."""
        self.assertIn("boltz", _runnable_predictors())
        self.assertGreaterEqual(len(_runnable_predictors()), 2)

    def test_a_worker_id_names_the_status_file(self):
        for backend in _runnable_predictors():
            with self.subTest(backend=backend):
                farm = self._run(backend, {"LN3DP_WORKER_ID": "local-test_7"})
                statuses = sorted(p.name for p in (farm / "STATUSES").iterdir())
                self.assertEqual(statuses, ["status.local-test_7"])
                line = (farm / "STATUSES" / "status.local-test_7").read_text()
                self.assertTrue(line.startswith("1 "), line)

    def test_slurm_still_names_it_after_the_array_task(self):
        """Unchanged for every run that has a scheduler."""
        for backend in _runnable_predictors():
            with self.subTest(backend=backend):
                farm = self._run(backend, {"SLURM_ARRAY_JOB_ID": "5501",
                                           "SLURM_ARRAY_TASK_ID": "3"})
                statuses = sorted(p.name for p in (farm / "STATUSES").iterdir())
                self.assertEqual(statuses, ["status.5501_3"])

    def test_the_worker_id_wins_over_a_stray_slurm_variable(self):
        """A workstation run started from inside an interactive Slurm
        allocation inherits SLURM_* variables that describe the allocation,
        not the worker. The executor's own id has to win, or every worker in
        the pool shares the allocation's one file."""
        for backend in _runnable_predictors():
            with self.subTest(backend=backend):
                farm = self._run(backend, {"SLURM_ARRAY_JOB_ID": "5501",
                                           "SLURM_ARRAY_TASK_ID": "3",
                                           "LN3DP_WORKER_ID": "local-test_2"})
                statuses = sorted(p.name for p in (farm / "STATUSES").iterdir())
                self.assertEqual(statuses, ["status.local-test_2"])


if __name__ == "__main__":
    unittest.main()
