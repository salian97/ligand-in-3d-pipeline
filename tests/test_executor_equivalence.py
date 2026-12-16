"""
The same input through every executor must give the same answer.

The plan's verification for Phase 23, and the one that matters: an executor
decides *how* cases are fanned out, never *what* comes back. If two of them
produce different `final_results.csv` or `qa_report.csv` for one input, one
of them is wrong.

Every executor that can run without a cluster is run here, on one input that
takes every path a run can take:

* a batch that succeeds;
* a batch with two cases, one of which Boltz-2 silently skips while the
  batch still exits 0 -- the per-case failure a batch exit code hides;
* a batch that fails once and succeeds in a retry round;
* a batch that fails every time and runs out of rounds;
* a row filtered out before any YAML is written.

`slurm` is run too, by doing what Slurm does with an array job -- running
the generated array_job.sh once per task with SLURM_ARRAY_JOB_ID and
SLURM_ARRAY_TASK_ID set -- so its striding, its walltime guard and its
per-task file naming meet the real runner. META-Farm is the one executor
not here: simulating it would mean reimplementing submit.run.

Paths are the one legitimate difference -- each run has its own directory --
so each report has its run's root replaced before comparison. Nothing else
is normalised: not row order, not a single value.

    python -m unittest tests.test_executor_equivalence -v
"""

import contextlib
import csv
import io
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from ln3d_pipeline import executors
from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.executors.base import NoSchedulerExecutor
from ln3d_pipeline.executors.parallel import gnu_parallel
from ln3d_pipeline.executors.slurm import SCRIPT_NAME, SlurmArrayExecutor, task_count

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_BOLTZ = REPO_ROOT / "tests" / "fixtures" / "fake_boltz"
HAVE_GNU_PARALLEL = gnu_parallel() is not None

#: (target, sequence, ligand, smiles). Every sequence is distinct, so every
#: target gets its own batch.
INPUT = [
    ("P00001", "MKVLWAALLVTFLAGCAKAKAVLVPVLYLLVCAAGL", "DB00001", "CC(=O)Oc1ccccc1C(=O)O"),
    ("P00001", "MKVLWAALLVTFLAGCAKAKAVLVPVLYLLVCAAGL", "DB00002", "C1=CC=CC=C1"),
    ("P00002", "MSTNPKPQRKTKRNTNRRPQDVKFPGGGQIVGGVY", "DB00003", "CCO"),
    ("P00003", "MADEEKLPPGWEKRMSRSSGRVYYFNHITNASQW", "DB00004", "CCN"),
    ("P00004", "MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRGS", "DB00005", "CC(C)O"),
    ("P00005", "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDP", "DB00006", "not_a_valid_smiles!!!"),
]
SUCCEEDS, SKIPPED_INSIDE, RETRIED, EXHAUSTED = "P00004", "P00001", "P00002", "P00003"


class SimulatedSlurm(SlurmArrayExecutor):
    """What Slurm does with an array job, done here: run array_job.sh once
    per task with the variables Slurm sets. One after another -- if the
    answer depended on which tasks ran at once, that would be a bug worth
    finding, and the pool executors run concurrently anyway."""

    _next_job = 7000

    def submit(self, farm_dir, n_cases):
        SimulatedSlurm._next_job += 1
        job = str(SimulatedSlurm._next_job)
        for task in range(1, task_count(n_cases) + 1):
            env = {**os.environ, "SLURM_ARRAY_JOB_ID": job, "SLURM_ARRAY_TASK_ID": str(task)}
            subprocess.run(["bash", SCRIPT_NAME], cwd=farm_dir, env=env, check=True,
                           capture_output=True, text=True)
        return [job]

    # Stage C and D in this process, where Slurm would have chained them.
    chain = NoSchedulerExecutor.chain


def run_pipeline(executor_name: str, root: Path, *, use_gnu: bool = True) -> dict:
    """Stage A to the QA report for INPUT on one executor. Returns the run's
    two reports, with its root replaced, plus its orchestration state."""
    from ln3d_pipeline import prepare_farm
    from ln3d_pipeline.generate_yamls import run as stage_a

    run_dir = root / "equivalence-run"
    input_csv = root / "input.csv"
    with open(input_csv, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["UniProt ID", "Protein Sequence", "DrugBank ID", "Drug SMILES"])
        writer.writerows(INPUT)
    venv = root / "venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "activate").write_text("")

    state_dir = root / "state"
    path = os.pathsep.join([str(FAKE_BOLTZ), str(Path(sys.executable).parent),
                            os.environ.get("PATH", "")])
    patches = [
        mock.patch.object(cluster_settings, "STATE_DIR", state_dir),
        mock.patch.object(cluster_settings, "RUN_LEDGER_PATH", state_dir / "run_ledger.csv"),
        mock.patch.object(cluster_settings, "MAX_PROTEIN_LENGTH", 50),
        # Conformers are Stage A's and appear in neither report.
        mock.patch.object(cluster_settings, "GENERATE_CONFORMERS", False),
        mock.patch.object(cluster_settings, "EXECUTOR", executor_name),
        mock.patch.object(cluster_settings, "LOCAL_GPUS", "none"),
        mock.patch.object(cluster_settings, "LOCAL_WORKERS", 2),
        # Fewer tasks than batches, so the slurm executor strides.
        mock.patch.object(cluster_settings, "MAX_FARM_JOBS", 2),
        mock.patch.object(cluster_settings, "MODULES", []),
        mock.patch.object(cluster_settings, "VENV_PATH", str(root / "venv")),
        mock.patch("ln3d_pipeline.prepare_farm.QUOTA_GUARD_THRESHOLD_PCT", None),
        mock.patch.dict(executors.EXECUTORS, {"slurm": SimulatedSlurm()}),
        mock.patch("ln3d_pipeline.executors.parallel.gnu_parallel",
                   return_value=gnu_parallel() if use_gnu else None),
        mock.patch.dict(os.environ, {"PATH": path}),
    ]
    with contextlib.ExitStack() as stack:
        for patch in patches:
            stack.enter_context(patch)
        quiet = io.StringIO()
        with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
            stage_a(run_dir, input_csv)

        with open(run_dir / "subdirectory_key.csv") as handle:
            code_of = {row["target_id"]: row["subdir_code"] for row in csv.DictReader(handle)}
        skipped = sorted((run_dir / "yamls" / code_of[SKIPPED_INSIDE]).glob("*DB00002*.yaml"))
        assert len(skipped) == 1, skipped
        stack.enter_context(mock.patch.dict(os.environ, {
            "FAKE_BOLTZ_FAIL_FIRST": code_of[RETRIED],
            "FAKE_BOLTZ_FAIL_ALWAYS": code_of[EXHAUSTED],
            "FAKE_BOLTZ_SKIP": skipped[0].stem,
        }))
        argv = ["prepare_farm", "--run-dir", str(run_dir), "--max-rounds", "3",
                "--chain-stage-c"]
        with mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
            prepare_farm.main()

    consolidated = run_dir / "consolidated"
    return {
        "final_results.csv": (consolidated / "final_results.csv").read_text().replace(str(root), "<root>"),
        "qa_report.csv": (consolidated / "qa_report.csv").read_text().replace(str(root), "<root>"),
        "state": json.loads((run_dir / "orchestration_state.json").read_text()),
        "run_dir": run_dir,
    }


#: (label, executor, use GNU Parallel). Each is a separate run of INPUT.
VARIANTS = [("local", "local", False), ("parallel via xargs", "parallel", False),
            ("slurm, simulated", "slurm", False)]
if HAVE_GNU_PARALLEL:
    VARIANTS.append(("parallel via GNU Parallel", "parallel", True))

#: What a status file is named under each executor: the worker's id.
WORKER_PREFIX = {"local": "status.local-", "parallel": "status.parallel-", "slurm": "status.70"}


class EquivalenceTest(unittest.TestCase):
    """One run per executor, once for the class; every test compares them."""

    @classmethod
    def setUpClass(cls):
        cls._tmps, cls.runs = [], {}
        for label, name, use_gnu in VARIANTS:
            tmp = TemporaryDirectory()
            cls._tmps.append(tmp)
            cls.runs[label] = (name, run_pipeline(name, Path(tmp.name), use_gnu=use_gnu))

    @classmethod
    def tearDownClass(cls):
        for tmp in cls._tmps:
            tmp.cleanup()

    def _reference(self):
        return self.runs["local"][1]

    def test_the_scenario_takes_every_path_a_run_can_take(self):
        """Guards the comparison against a scenario that has quietly stopped
        exercising anything: if every case simply succeeded, every executor
        would agree and prove very little."""
        rows = csv.DictReader(io.StringIO(self._reference()["qa_report.csv"]))
        status = {(r["Ligand ID"], r["Target ID"]): r["status"] for r in rows}
        self.assertEqual(status, {
            ("DB00005", SUCCEEDS): "SUCCESS",
            ("DB00001", SKIPPED_INSIDE): "SUCCESS",
            ("DB00002", SKIPPED_INSIDE): "FAILED_PREDICTION",
            ("DB00003", RETRIED): "SUCCESS",
            ("DB00004", EXHAUSTED): "PERMANENT_FAIL_MAX_ROUNDS",
            ("DB00006", "P00005"): "FILTERED_OUT",
        })
        self.assertEqual(len(self._reference()["state"]["rounds"]), 3)

    def test_every_executor_writes_the_same_final_results(self):
        for label, (_, run) in self.runs.items():
            with self.subTest(executor=label):
                self.assertEqual(run["final_results.csv"],
                                 self._reference()["final_results.csv"])

    def test_every_executor_writes_the_same_qa_report(self):
        for label, (_, run) in self.runs.items():
            with self.subTest(executor=label):
                self.assertEqual(run["qa_report.csv"], self._reference()["qa_report.csv"])

    def test_every_executor_took_the_same_rounds(self):
        """Not one of the two files, but how they were reached: the same
        classification each round, the same permanent failures, the same
        ending. Two executors that agreed on the reports by different routes
        would be agreeing by accident."""
        def shape(state):
            return (state["final_status"],
                    [(r["round"], r["counts"], r["n_cases"]) for r in state["rounds"]],
                    sorted((f["pair_key"], f["status"], f["round"])
                           for f in state["permanent_fails"]))

        for label, (_, run) in self.runs.items():
            with self.subTest(executor=label):
                self.assertEqual(shape(run["state"]), shape(self._reference()["state"]))

    def test_each_run_really_used_its_own_executor(self):
        """A run that fell back to another executor would pass every
        comparison above and prove nothing. The state records the executor,
        and every status file is named after that executor's workers."""
        for label, (name, run) in self.runs.items():
            with self.subTest(executor=label):
                self.assertEqual(run["state"]["executor"], name)
                statuses = sorted(p.name for p in run["run_dir"].glob("round_*/*/STATUSES/*"))
                self.assertTrue(statuses)
                self.assertTrue(all(s.startswith(WORKER_PREFIX[name]) for s in statuses),
                                statuses)

    def test_gnu_parallel_was_really_used_where_it_is_installed(self):
        if not HAVE_GNU_PARALLEL:
            self.skipTest("GNU parallel is not installed here")
        run = self.runs["parallel via GNU Parallel"][1]
        self.assertTrue(list(run["run_dir"].glob("round_1/*/MISC/parallel.joblog")))
        xargs = self.runs["parallel via xargs"][1]
        self.assertFalse(list(xargs["run_dir"].glob("round_1/*/MISC/parallel.joblog")))


if __name__ == "__main__":
    unittest.main()
