"""
Where the MSA stage runs, and what holds the rest of the run behind it.

The ColabFold server needs internet and almost no CPU, so it runs inline on
a login node. A local MMseqs2 search against ~578 GB of databases is the
opposite on every axis and must not be there at all. Selecting it therefore
changes the *shape* of a run: the stage becomes a job, and Stage B is held
behind it -- not merely the farm, because Stage B reads the precompute
failure log to decide which cases have no alignment and must be excluded.
Run it early and those cases get submitted to fold with no MSA at all,
which is the silent-loss failure this project keeps finding.

    python -m unittest tests.test_msa_job -v
"""

import io
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]


class ChainStageCTest(unittest.TestCase):
    """Stage B is the only thing that knows round 1's job ids, so it is the
    only thing that can submit Stage C behind them. That used to live in
    bin/submit_pipeline.sh, which works right up until Stage B itself is a
    job and there is no login-node script left to do it."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.run_dir = Path(self._tmp.name) / "run"
        (self.run_dir / "yamls").mkdir(parents=True)
        (self.run_dir / "subdirectory_key.csv").write_text(
            "subdir_code,target_id,backend\n"
            "0001,P00533,boltz\n"
            "0002,P04637,boltz\n"
        )

    def tearDown(self):
        self._tmp.cleanup()

    def _run_stage_b(self, *extra_args):
        from ln3d_pipeline import prepare_farm
        from ln3d_pipeline.config import cluster_settings
        from ln3d_pipeline.executors import base as executor_base
        from ln3d_pipeline.executors.metafarm import MetaFarmExecutor

        argv = [
            "prepare_farm", "--run-dir", str(self.run_dir), "--max-rounds", "4",
            *extra_args,
        ]
        # Patched underneath the executor rather than around it, so the path
        # from Stage B through Executor.chain to sbatch is the real one.
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(cluster_settings, "EXECUTOR", "metafarm"), \
                mock.patch.object(prepare_farm, "build_farm", return_value=2), \
                mock.patch.object(MetaFarmExecutor, "submit",
                                  return_value=["4001", "4002"]), \
                mock.patch.object(executor_base, "submit_sbatch",
                                  return_value="4100") as submit, \
                mock.patch("sys.stdout.write"):
            printed = []
            with mock.patch("builtins.print", side_effect=printed.append):
                prepare_farm.main()
        return submit, json.loads(printed[-1])

    def test_stage_c_is_submitted_behind_round_ones_jobs(self):
        submit, reported = self._run_stage_b("--chain-stage-c")

        submit.assert_called_once()
        args, kwargs = submit.call_args
        self.assertEqual(Path(args[0]).name, "stage_c_orchestrate.sh")
        self.assertEqual(
            args[1],
            ["--run-dir", str(self.run_dir), "--round", "1", "--max-rounds", "4"],
        )
        self.assertEqual(kwargs["dependency_job_ids"], ["4001", "4002"])
        self.assertEqual(reported["stage_c_job_id"], "4100")

    def test_the_dependency_is_afterany_not_afterok(self):
        """A metajob that hits its own walltime exits non-zero even when it
        produced perfectly good statuses worth classifying. Under afterok
        Stage C would never be scheduled and the run would end with no QA
        report at all -- the same reasoning as everywhere else in the chain
        (slurm_utils.submit_sbatch), and the reason it is stated here too."""
        submit, _ = self._run_stage_b("--chain-stage-c")
        self.assertEqual(submit.call_args.kwargs["dependency_type"], "afterany")

    def test_nothing_is_submitted_unless_asked(self):
        """Stage C is chained once per round. bin/submit_pipeline.sh asking
        for it and Stage B doing it anyway would submit it twice."""
        submit, reported = self._run_stage_b()
        submit.assert_not_called()
        self.assertEqual(reported["stage_c_job_id"], "")


class SettingsBridgeTest(unittest.TestCase):
    """`#SBATCH` directives are parsed before a script runs, so a shell
    script cannot read cluster_settings.py directly -- print_settings is the
    bridge. The provider decision has to cross it too, because it decides
    which half of bin/submit_pipeline.sh executes."""

    def _settings(self, **env):
        result = subprocess.run(
            [sys.executable, "-m", "ln3d_pipeline.print_settings"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
            env={**os.environ, **env},
        )
        values = {}
        for line in result.stdout.splitlines():
            name, _, value = line.partition("=")
            values[name] = value.strip('"')
        return values

    def test_the_shell_is_told_which_provider_and_where_it_runs(self):
        settings = self._settings(LN3DP_MSA_PROVIDER="colabfold")
        self.assertEqual(settings["MSA_PROVIDER_NAME"], "colabfold")
        self.assertEqual(settings["MSA_NEEDS_COMPUTE_NODE"], "0")

    def test_a_provider_that_cannot_run_is_reported_as_an_empty_name(self):
        """Rather than a traceback out of a settings dump. The shell fails
        with its own message, before Stage A has spent a job generating
        YAMLs that could never be folded."""
        settings = self._settings(
            LN3DP_MSA_PROVIDER="mmseqs2",
            LN3DP_MSA_MMSEQS2_VENV="/nonexistent/venv",
            LN3DP_MSA_DATABASES="/nonexistent/databases",
        )
        self.assertEqual(settings["MSA_PROVIDER_NAME"], "")
        self.assertEqual(settings["MSA_NEEDS_COMPUTE_NODE"], "0")

    def test_the_msa_job_knows_which_modules_to_load(self):
        """mmseqs is a binary on PATH, not a wheel: colabfold_search cannot
        find it without the module, and the job would fail every sequence
        for a reason that looks like a missing database."""
        self.assertIn("mmseqs2", self._settings()["MSA_MODULES"])


class SubmitScriptTest(unittest.TestCase):
    """Two structural properties of bin/submit_pipeline.sh. Shell is the one
    layer the test suite cannot execute here -- it needs Slurm, a venv and
    modules -- and both of these fail silently rather than loudly if they
    are ever dropped."""

    @classmethod
    def setUpClass(cls):
        cls.script = (REPO_ROOT / "bin" / "submit_pipeline.sh").read_text()

    def test_the_local_search_becomes_a_job_with_stage_b_behind_it(self):
        """afterok, unlike the rest of the chain: the MSA job already
        distinguishes "some sequences failed" from "could not run at all",
        and a farm built against an empty cache would fold every case with
        no alignment rather than fail."""
        self.assertIn("MSA_NEEDS_COMPUTE_NODE", self.script)
        self.assertIn("slurm/stage_msa_precompute.sh", self.script)
        self.assertIn('--dependency="afterok:${MSA_JOB_ID}"', self.script)
        self.assertIn("slurm/stage_b_prepare_farm.sh", self.script)

    def test_the_inline_path_still_chains_stage_c(self):
        """Stage B stopped submitting Stage C from the shell and started
        doing it itself. Lose the flag and round 1 runs, finishes, and
        nothing ever classifies it: no retries, no QA report, no error."""
        self.assertIn("--chain-stage-c", self.script)

    def test_both_job_scripts_exist_and_are_executable(self):
        for name in ("stage_msa_precompute.sh", "stage_b_prepare_farm.sh"):
            path = REPO_ROOT / "slurm" / name
            self.assertTrue(path.is_file(), f"{name} is missing")
            self.assertTrue(os.access(path, os.X_OK), f"{name} is not executable")


class PrecomputeExitContractTest(unittest.TestCase):
    """What the MSA stage's exit code promises the rest of the run.

    The whole chain hangs off this. ``afterok`` holds Stage B behind the MSA
    job, so an exit the shell forgives is an exit that lets a GPU farm start
    against whatever happens to be in the cache.

        0   every sequence has an alignment
        1   some failed; carry on, Stage B excludes them
        2+  could not run; Stage B must not start
    """

    def test_a_crash_is_not_reported_as_some_sequences_failing(self):
        """D-36: an unhandled traceback makes Python exit 1.

        1 is the one code that means "carry on". A crash that produced zero
        alignments would satisfy afterok, the farm would be submitted, and the
        entire run would fold with no MSA while every stage reported success.
        """
        from ln3d_pipeline.framework import precompute_msas

        def explode():
            raise RuntimeError("the database went away mid-search")

        with mock.patch.object(precompute_msas, "main", explode):
            with mock.patch("sys.stderr", new=io.StringIO()):
                code = precompute_msas.run_cli()

        self.assertGreaterEqual(
            code, 2,
            "a crash must not be indistinguishable from a few failed sequences",
        )

    def test_a_clean_run_still_exits_zero(self):
        from ln3d_pipeline.framework import precompute_msas

        with mock.patch.object(precompute_msas, "main", lambda: 0):
            self.assertEqual(precompute_msas.run_cli(), 0)

    def test_some_sequences_failing_still_exits_one(self):
        """The forgiving code must stay forgiving: these runs should continue."""
        from ln3d_pipeline.framework import precompute_msas

        with mock.patch.object(precompute_msas, "main", lambda: 1):
            self.assertEqual(precompute_msas.run_cli(), 1)

    def test_an_explicit_exit_code_is_passed_through(self):
        """argparse exits via SystemExit; swallowing it would mask --help."""
        from ln3d_pipeline.framework import precompute_msas

        def argparse_style_exit():
            raise SystemExit(2)

        with mock.patch.object(precompute_msas, "main", argparse_style_exit):
            with self.assertRaises(SystemExit) as caught:
                precompute_msas.run_cli()
        self.assertEqual(caught.exception.code, 2)

    def test_the_job_script_treats_two_as_fatal_and_one_as_survivable(self):
        """The Python side is only half the contract; the shell reads it."""
        script = (REPO_ROOT / "slurm" / "stage_msa_precompute.sh").read_text()
        self.assertIn('-ge 2', script)
        self.assertIn('exit "$PRECOMPUTE_RC"', script)


if __name__ == "__main__":
    unittest.main()
