"""
The local executor: a pool of workers on this machine, and no scheduler.

The end-to-end test here is the first in this suite to run a real farm:
Stage A writes YAMLs, Stage B builds a farm and the pool runs the farm's
own single_case.sh on every batch, against a stand-in `boltz`
(tests/fixtures/fake_boltz), and Stage C and Stage D then run in the same
process. Nothing about it needs Slurm, a GPU or the network, which is the
point of the executor and why CI can run it.

    python -m unittest tests.test_local_executor -v
"""

import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from ln3d_pipeline import executors
from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.connectors.base import FarmResources
from ln3d_pipeline.executors.base import ExecutorError
from ln3d_pipeline.executors.local import (
    LAUNCH_FILE,
    LocalExecutor,
    plan_workers,
    visible_gpus,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_BOLTZ = REPO_ROOT / "tests" / "fixtures" / "fake_boltz"
LOCAL = LocalExecutor()
GPU = FarmResources(cpus_per_task=4, mem="8G", runtime="1:00:00", gpu_spec="h100:1")
CPU = FarmResources(cpus_per_task=4, mem="8G", runtime="1:00:00", gpu_spec=None)


class GpuDiscoveryTest(unittest.TestCase):

    def test_a_named_list_is_used_as_given(self):
        self.assertEqual(visible_gpus("0, 2"), ["0", "2"])
        self.assertEqual(visible_gpus("MIG-3a1b"), ["MIG-3a1b"])

    def test_none_means_none(self):
        self.assertEqual(visible_gpus("none"), [])
        self.assertEqual(visible_gpus(""), [])

    def test_auto_takes_what_an_allocation_granted(self):
        """Inside a Slurm GPU allocation CUDA_VISIBLE_DEVICES names the
        cards granted -- not every card on the node."""
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,3"}):
            self.assertEqual(visible_gpus("auto"), ["2", "3"])

    def test_auto_with_an_empty_grant_is_none(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            self.assertEqual(visible_gpus("auto"), [])

    def test_auto_otherwise_counts_what_nvidia_smi_lists(self):
        env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
        listing = ("GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-1)\n"
                   "GPU 1: NVIDIA H100 80GB HBM3 (UUID: GPU-2)\n")
        done = subprocess.CompletedProcess([], 0, listing, "")
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("shutil.which", return_value="/usr/bin/nvidia-smi"), \
                mock.patch("subprocess.run", return_value=done):
            self.assertEqual(visible_gpus("auto"), ["0", "1"])

    def test_no_nvidia_smi_is_no_gpus(self):
        env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("shutil.which", return_value=None):
            self.assertEqual(visible_gpus("auto"), [])


class SizingTest(unittest.TestCase):

    def _plan(self, resources, n_cases, *, gpus="0,1", workers=0, cpus=16):
        with mock.patch.object(cluster_settings, "LOCAL_GPUS", gpus), \
                mock.patch.object(cluster_settings, "LOCAL_WORKERS", workers), \
                mock.patch("ln3d_pipeline.executors.local.available_cpus", return_value=cpus):
            return plan_workers(bool(resources.gpu_spec), resources.cpus_per_task, n_cases)

    def test_one_worker_per_gpu_each_pinned_to_its_own(self):
        self.assertEqual(self._plan(GPU, 10), ["0", "1"])

    def test_never_more_workers_than_cases(self):
        self.assertEqual(self._plan(GPU, 1), ["0"])

    def test_asking_for_more_workers_than_gpus_shares_them_round_robin(self):
        self.assertEqual(self._plan(GPU, 10, workers=3), ["0", "1", "0"])

    def test_a_gpu_backend_with_no_gpu_is_refused(self):
        """Started anyway, every case would fail, be classified and be
        retried until max_rounds -- hours to learn what is known now."""
        with self.assertRaises(ExecutorError) as caught:
            self._plan(GPU, 10, gpus="none")
        self.assertIn("LN3DP_LOCAL_WORKERS", str(caught.exception))

    def test_asking_for_workers_says_you_mean_it(self):
        self.assertEqual(self._plan(GPU, 10, gpus="none", workers=2), [None, None])

    def test_a_cpu_backend_fits_its_cores_per_task_into_the_cores_here(self):
        self.assertEqual(self._plan(CPU, 10, gpus="none", cpus=16), [None] * 4)
        self.assertEqual(self._plan(CPU, 10, gpus="none", cpus=3), [None])


class PoolFixture(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.farm = Path(self._tmp.name) / "farm"
        self.farm.mkdir()

    def tearDown(self):
        self._tmp.cleanup()

    def make_farm(self, n_cases, runner_body):
        (self.farm / "table.dat").write_text(
            "".join(f"{i} /batches/{i:04d}\n" for i in range(1, n_cases + 1)))
        (self.farm / "single_case.sh").write_text(f"#!/bin/bash\n{runner_body}\n")

    def run_pool(self, n_cases, resources=GPU, gpus="0,1", workers=0):
        with mock.patch.object(cluster_settings, "LOCAL_GPUS", gpus), \
                mock.patch.object(cluster_settings, "LOCAL_WORKERS", workers), \
                contextlib.redirect_stderr(io.StringIO()):
            LOCAL.prepare(self.farm, resources)
            return LOCAL.submit(self.farm, n_cases)

    def log(self):
        return [line.split() for line in (self.farm / "ran.log").read_text().splitlines()]


class PoolTest(PoolFixture):

    RECORD = ('echo "$2 $LN3DP_WORKER_ID ${CUDA_VISIBLE_DEVICES:-none} '
              '${OMP_NUM_THREADS:-unset}" >> ran.log')

    def test_every_case_runs_once_and_each_worker_keeps_its_own_gpu(self):
        self.make_farm(7, self.RECORD)
        ids = self.run_pool(7)

        rows = self.log()
        self.assertEqual(sorted(int(r[0]) for r in rows), list(range(1, 8)))
        gpu_of = {}
        for _, worker, gpu, _ in rows:
            gpu_of.setdefault(worker, set()).add(gpu)
        self.assertEqual(len(gpu_of), 2, "two GPUs, two workers")
        self.assertTrue(all(len(g) == 1 for g in gpu_of.values()), gpu_of)
        self.assertEqual(sorted(g for gs in gpu_of.values() for g in gs), ["0", "1"])
        self.assertTrue(all(w.startswith(ids[0] + "_") for w in gpu_of))

    def test_workers_get_a_share_of_the_cores_not_all_of_them(self):
        self.make_farm(2, self.RECORD)
        env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.run_pool(2)
        self.assertTrue(all(r[3] != "unset" for r in self.log()))

    def test_cases_run_concurrently(self):
        self.make_farm(4, 'echo "$2 start `date +%s.%N`" >> ran.log; sleep 1; '
                          'echo "$2 end `date +%s.%N`" >> ran.log')
        self.run_pool(4)
        spans = {}
        for case, what, when in self.log():
            spans.setdefault(case, {})[what] = float(when)
        intervals = sorted((s["start"], s["end"]) for s in spans.values())
        overlapping = any(b_start < a_end for (_, a_end), (b_start, _)
                          in zip(intervals, intervals[1:]))
        self.assertTrue(overlapping, intervals)

    def test_a_failing_case_does_not_stop_the_pool(self):
        """Its outcome is the runner's to record in STATUSES/."""
        self.make_farm(4, 'echo "$2" >> ran.log; [ "$2" != 2 ] || exit 1')
        self.run_pool(4)
        self.assertEqual(sorted(int(r[0]) for r in self.log()), [1, 2, 3, 4])

    def test_a_gpu_backend_with_no_gpu_runs_nothing(self):
        self.make_farm(2, self.RECORD)
        with self.assertRaises(ExecutorError):
            self.run_pool(2, gpus="none")
        self.assertFalse((self.farm / "ran.log").exists())
        self.assertFalse((self.farm / LAUNCH_FILE).exists())

    def test_each_worker_logs_to_its_own_file(self):
        self.make_farm(4, 'echo "case $2"')
        ids = self.run_pool(4)
        logs = sorted(p.name for p in (self.farm / "OUTPUT").iterdir())
        self.assertEqual(logs, [f"{ids[0]}_1.out", f"{ids[0]}_2.out"])


class InlineChainTest(unittest.TestCase):

    def test_a_chained_stage_is_called_in_process(self):
        with mock.patch("ln3d_pipeline.consolidate_and_qa.main") as stage_d:
            result = LOCAL.chain(Path("slurm/stage_d_consolidate.sh"), ["--run-dir", "/r"],
                                 after=["local-1"])
        stage_d.assert_called_once_with(["--run-dir", "/r"])
        self.assertEqual(result, "inline")

    def test_its_output_goes_to_stderr_so_stage_bs_json_stays_alone(self):
        def chatty(argv):
            print("Round 1: no cases left to retry.")

        out, err = io.StringIO(), io.StringIO()
        with mock.patch("ln3d_pipeline.orchestrate.main", side_effect=chatty), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            LOCAL.chain(Path("slurm/stage_c_orchestrate.sh"), ["--run-dir", "/r"])
        self.assertEqual(out.getvalue(), "")
        self.assertIn("no cases left", err.getvalue())

    def test_a_stage_it_does_not_know_is_refused(self):
        with self.assertRaises(ExecutorError):
            LOCAL.chain(Path("slurm/stage_e_upload.sh"), [])

    def test_everything_submitted_is_already_finished(self):
        self.assertTrue(LOCAL.poll(["local-1"]))
        self.assertIsNone(LOCAL.cancel(["local-1"]))
        self.assertFalse(LOCAL.has_scheduler)


class SelectionTest(unittest.TestCase):

    def test_auto_falls_back_to_local_where_there_is_no_scheduler(self):
        env = {k: v for k, v in os.environ.items() if k != "LMOD_CMD"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("shutil.which", return_value=None):
            self.assertEqual(executors.resolve("auto").name, "local")

    def test_the_shell_is_told_there_is_no_scheduler(self):
        """bin/submit_pipeline.sh branches on this before it does anything."""
        env = {**os.environ, "LN3DP_EXECUTOR": "local"}
        done = subprocess.run([sys.executable, "-m", "ln3d_pipeline.print_settings"],
                              cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=True)
        values = dict(line.split("=", 1) for line in done.stdout.splitlines() if "=" in line)
        self.assertEqual(values["EXECUTOR"], "local")
        self.assertEqual(values["EXECUTOR_HAS_SCHEDULER"], "0")

    def test_an_unusable_executor_reaches_the_shell_as_an_empty_name(self):
        env = {**os.environ, "LN3DP_EXECUTOR": "nonsense"}
        done = subprocess.run([sys.executable, "-m", "ln3d_pipeline.print_settings"],
                              cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=True)
        self.assertIn("EXECUTOR=\n", done.stdout)


class EndToEndTest(unittest.TestCase):
    """Stage A to the QA report on the local executor, in one process."""

    PAIRS = [
        ("P00001", "MKVLWAALLVTFLAGCAKAKAVLVPVLYLLVCAAGL", "DB00001", "CC(=O)Oc1ccccc1C(=O)O"),
        ("P00001", "MKVLWAALLVTFLAGCAKAKAVLVPVLYLLVCAAGL", "DB00002", "C1=CC=CC=C1"),
        ("P00002", "MSTNPKPQRKTKRNTNRRPQDVKFPGGGQIVGGVY", "DB00003", "CCO"),
    ]

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.run_dir = self.work / "run"
        self.input_csv = self.work / "input.csv"
        with open(self.input_csv, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["UniProt ID", "Protein Sequence", "DrugBank ID", "Drug SMILES"])
            writer.writerows(self.PAIRS)

        state_dir = self.work / "state"
        path = os.pathsep.join([str(FAKE_BOLTZ), str(Path(sys.executable).parent),
                                os.environ.get("PATH", "")])
        self._patches = [
            mock.patch.object(cluster_settings, "STATE_DIR", state_dir),
            mock.patch.object(cluster_settings, "RUN_LEDGER_PATH", state_dir / "run_ledger.csv"),
            mock.patch.object(cluster_settings, "MAX_PROTEIN_LENGTH", 50),
            mock.patch.object(cluster_settings, "EXECUTOR", "local"),
            mock.patch.object(cluster_settings, "LOCAL_GPUS", "none"),
            # No GPU here, and the stand-in boltz needs none: say so.
            mock.patch.object(cluster_settings, "LOCAL_WORKERS", 2),
            # The guard reads df on the temporary directory's filesystem,
            # whose fullness is nothing to do with this test.
            mock.patch("ln3d_pipeline.prepare_farm.QUOTA_GUARD_THRESHOLD_PCT", None),
            mock.patch.dict(os.environ, {"PATH": path}),
        ]
        for patch in self._patches:
            patch.start()

    def tearDown(self):
        for patch in reversed(self._patches):
            patch.stop()
        self._tmp.cleanup()

    def _run(self, fail=()):
        """Stage A, then Stage B with --chain-stage-c, which on this executor
        is the whole rest of the run. `fail` picks batches, by their index in
        subdirectory_key.csv, whose first attempt the stand-in boltz fails."""
        from ln3d_pipeline import prepare_farm
        from ln3d_pipeline.generate_yamls import run as stage_a

        with contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            stage_a(self.run_dir, self.input_csv)
        with open(self.run_dir / "subdirectory_key.csv") as handle:
            codes = [row["subdir_code"] for row in csv.DictReader(handle)]
        argv = ["prepare_farm", "--run-dir", str(self.run_dir), "--max-rounds", "3",
                "--chain-stage-c"]
        out = io.StringIO()
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.dict(os.environ, {
                    "FAKE_BOLTZ_FAIL_FIRST": ",".join(codes[i] for i in fail)}), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            prepare_farm.main()
        return json.loads(out.getvalue().strip().splitlines()[-1]), codes

    def _qa(self):
        with open(self.run_dir / "consolidated" / "qa_report.csv") as handle:
            return {(r["Ligand ID"], r["Target ID"]): r["status"] for r in csv.DictReader(handle)}

    def test_a_run_goes_from_yamls_to_a_qa_report_in_one_process(self):
        reported, _ = self._run()

        state = json.loads((self.run_dir / "orchestration_state.json").read_text())
        self.assertEqual(state["executor"], "local")
        self.assertEqual(state["final_status"], "DONE")
        self.assertEqual(len(state["rounds"]), 1)
        self.assertEqual(reported["stage_c_job_id"], "inline")
        self.assertEqual(reported["executor"], "local")

        self.assertEqual(self._qa(), {("DB00001", "P00001"): "SUCCESS",
                                      ("DB00002", "P00001"): "SUCCESS",
                                      ("DB00003", "P00002"): "SUCCESS"})
        with open(self.run_dir / "consolidated" / "final_results.csv") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 3)

        farm = self.run_dir / "round_1" / "boltz2_farm"
        statuses = sorted(p.name for p in (farm / "STATUSES").iterdir())
        self.assertTrue(statuses and all(s.startswith("status.local-") for s in statuses),
                        statuses)

    def test_a_failed_batch_is_retried_in_a_second_round_on_the_same_executor(self):
        """Stage C, running in-process, builds round 2 holding only the
        failed batch, runs it on the same pool, and chains Stage D."""
        _, codes = self._run(fail=[0])

        state = json.loads((self.run_dir / "orchestration_state.json").read_text())
        self.assertEqual(state["final_status"], "DONE")
        self.assertEqual(len(state["rounds"]), 2)
        self.assertEqual(state["rounds"][0]["counts"]["RETRY"], 1)
        retry_table = Path(state["rounds"][1]["farm_dirs"][0]) / "table.dat"
        retried = [Path(line.split(" ", 1)[1]).name
                   for line in retry_table.read_text().splitlines()]
        self.assertEqual(retried, [codes[0]], "only the failed batch is re-run")
        self.assertEqual(set(self._qa().values()), {"SUCCESS"})


class StageAScriptTest(unittest.TestCase):
    """With no scheduler, bin/submit_pipeline.sh runs Stage A's own job
    script directly. There is no SLURM_SUBMIT_DIR then, and the script has
    to find the repository by itself -- from wherever it is started."""

    def test_stage_a_runs_from_outside_the_repository_without_slurm(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            venv = tmp / "venv" / "bin"
            venv.mkdir(parents=True)
            (venv / "activate").write_text("")   # the interpreter is already on PATH
            input_csv = tmp / "input.csv"
            with open(input_csv, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["UniProt ID", "Protein Sequence", "DrugBank ID", "Drug SMILES"])
                writer.writerow(EndToEndTest.PAIRS[0])
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(("LN3DP_", "SLURM_"))}
            env.update({
                "PATH": os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", "")]),
                "LN3DP_CONFIG": str(REPO_ROOT / "tests" / "fixtures" / "no_config.toml"),
                "LN3DP_MODULES": "",
                "LN3DP_VENV_PATH": str(tmp / "venv"),
                "LN3DP_STATE_DIR": str(tmp / "state"),
                "LN3DP_GENERATE_CONFORMERS": "0",
            })
            done = subprocess.run(
                ["bash", str(REPO_ROOT / "slurm" / "stage_a_generate_yamls.sh"),
                 str(tmp / "run"), str(input_csv)],
                cwd=tmp, env=env, capture_output=True, text=True, timeout=300)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            self.assertTrue((tmp / "run" / "stage_a.SUCCESS").exists())


class SubmitScriptLocalPathTest(unittest.TestCase):
    """bin/submit_pipeline.sh's no-scheduler path, read structurally. The
    whole script is not run here because its MSA step calls the ColabFold
    server; every piece it runs is exercised above."""

    @classmethod
    def setUpClass(cls):
        cls.script = (REPO_ROOT / "bin" / "submit_pipeline.sh").read_text()

    def test_it_parses(self):
        subprocess.run(["bash", "-n", str(REPO_ROOT / "bin" / "submit_pipeline.sh")], check=True)

    def test_stage_a_runs_the_job_script_itself_when_there_is_no_scheduler(self):
        self.assertIn('if [[ "$EXECUTOR_HAS_SCHEDULER" == "1" ]]; then\n  sbatch --wait', self.script)
        self.assertIn("bash slurm/stage_a_generate_yamls.sh", self.script)

    def test_the_msa_job_needs_a_scheduler_to_submit_it_to(self):
        self.assertIn('"$MSA_NEEDS_COMPUTE_NODE" == "1" && "$EXECUTOR_HAS_SCHEDULER" == "1"',
                      self.script)

    def test_stage_bs_json_is_its_last_line(self):
        self.assertIn("tail -n 1", self.script)

    def test_an_executor_can_be_named_on_the_command_line(self):
        self.assertIn('--executor) export LN3DP_EXECUTOR="$2"', self.script)

    def test_no_usable_executor_stops_it_before_stage_a(self):
        before_stage_a = self.script.split("# --- Stage A")[0]
        self.assertIn('if [[ -z "${EXECUTOR:-}" ]]', before_stage_a)


if __name__ == "__main__":
    unittest.main()
