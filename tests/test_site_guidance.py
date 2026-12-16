"""
What Ln3DP tells a person depends on what kind of machine they are on.

Until Phase 23 every instruction assumed an Alliance cluster: `module load`,
`pip install --no-index` from the wheelhouse, "stage it from a LOGIN node",
and a setup wizard that called a machine without Slurm broken. With the
local executor a workstation is a real deployment, and advice written for a
cluster is wrong there -- `--no-index` with no wheelhouse finds nothing at
all. So the doctor, the wizard and every connector's remedy now branch on
one question, `connectors.base.has_module_system()`.

    python -m unittest tests.test_site_guidance -v
"""

import io
import os
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from ln3d_pipeline import initialize
from ln3d_pipeline.connectors import PREDICTORS, all_connectors
from ln3d_pipeline.msa.mmseqs2 import MMseqs2Provider

REPO_ROOT = Path(__file__).resolve().parents[1]
CLUSTER_ONLY = ("module load", "--no-index", "virtualenv --no-download", "LOGIN node")


def without_lmod():
    env = {k: v for k, v in os.environ.items() if k != "LMOD_CMD"}
    return mock.patch.dict(os.environ, env, clear=True)


def with_lmod():
    return mock.patch.dict(os.environ, {"LMOD_CMD": "/usr/share/lmod/lmod/libexec/lmod"})


def remedies():
    """Every install instruction a connector or the MSA search can print."""
    found = {c.name: c.availability().remedy for c in all_connectors()}
    found["mmseqs2"] = MMseqs2Provider().availability().remedy
    return {name: text for name, text in found.items() if text}


class RemedyTest(unittest.TestCase):

    def test_off_a_cluster_no_remedy_gives_cluster_only_advice(self):
        with without_lmod():
            found = remedies()
        self.assertGreaterEqual(len(found), 4)
        for name, text in found.items():
            for phrase in CLUSTER_ONLY:
                with self.subTest(connector=name, phrase=phrase):
                    self.assertNotIn(phrase, text)

    def test_on_a_cluster_the_wheelhouse_recipes_are_unchanged(self):
        """The cluster recipes were verified on Nibi and must survive the
        split word for word where it matters."""
        with with_lmod():
            found = remedies()
        self.assertIn("pip install --no-index boltz", found["boltz"])
        self.assertIn("jaxlib==0.4.28+cuda12.cudnn89.computecanada", found["alphafold2"])
        self.assertIn("module load python/3.11.5", found["haddock3"])
        self.assertIn("module load python/3.11.5 hmmer", found["proabc2"])
        self.assertIn("module load mmseqs2", found["mmseqs2"])

    def test_alphafold2_off_a_cluster_keeps_the_pins_that_make_multimers_work(self):
        """The default resolution gives numpy 2 + jax 0.10, which folds
        monomers and raises on every multimer. The PyPI recipe must pin the
        same stack, and get CUDA through jax's own extra."""
        with without_lmod():
            text = PREDICTORS["alphafold2"].availability().remedy
        for pin in ("alphafold-colabfold==2.3.4", "'numpy<2'",
                    "'jax[cuda12]==0.4.28'", "dm-haiku==0.0.11"):
            self.assertIn(pin, text)


class DoctorExecutionTest(unittest.TestCase):
    """Run in a subprocess, so the settings and environment are exactly the
    ones given here."""

    def _doctor(self, *args, lmod=False, **env):
        environment = {k: v for k, v in os.environ.items()
                       if not k.startswith("LN3DP_") and (lmod or k != "LMOD_CMD")}
        environment["LN3DP_CONFIG"] = str(REPO_ROOT / "tests" / "fixtures" / "no_config.toml")
        environment.update(env)
        done = subprocess.run([sys.executable, "-m", "ln3d_pipeline.doctor", *args],
                              cwd=REPO_ROOT, env=environment, capture_output=True, text=True)
        return done.stdout, done.returncode

    def test_every_executor_is_listed_with_the_one_a_run_would_use(self):
        text, _ = self._doctor(LN3DP_EXECUTOR="local")
        section = text.split("How cases are run", 1)[1].split("\n\n", 1)[0]
        for name in ("metafarm", "slurm", "local", "parallel", "selected"):
            self.assertIn(f"  {name}", section)
        self.assertIn("every stage runs on this machine", section)

    def test_with_no_scheduler_slurms_placeholders_are_not_needed(self):
        """Otherwise --strict fails on every laptop for an account it will
        never charge."""
        text, _ = self._doctor(LN3DP_EXECUTOR="local")
        never_set = text.split("NEVER SET", 1)[1].split("\n\n", 1)[0] if "NEVER SET" in text else ""
        self.assertNotIn("SLURM_ACCOUNT", never_set)
        self.assertNotIn("MAIL_USER", never_set)
        self.assertIn("NOT NEEDED HERE", text)

    def test_with_a_scheduler_they_still_are(self):
        text, _ = self._doctor(LN3DP_EXECUTOR="slurm")
        never_set = text.split("NEVER SET", 1)[1].split("\n\n", 1)[0]
        self.assertIn("SLURM_ACCOUNT", never_set)
        self.assertNotIn("NOT NEEDED HERE", text)

    def test_a_named_executor_that_cannot_run_fails_strict(self):
        text, code = self._doctor("--strict", LN3DP_EXECUTOR="nonsense",
                                  LN3DP_VENV_PATH=sys.prefix)
        self.assertEqual(code, 1)
        self.assertIn("FAILED", text.split("How cases are run", 1)[1].split("\n\n", 1)[0])

    def test_a_workstation_with_no_gpu_is_told_before_it_tries(self):
        text, _ = self._doctor(LN3DP_EXECUTOR="local", LN3DP_LOCAL_GPUS="none")
        self.assertIn("No GPU is visible", text)

    def test_asking_for_workers_silences_that(self):
        text, _ = self._doctor(LN3DP_EXECUTOR="local", LN3DP_LOCAL_GPUS="none",
                               LN3DP_LOCAL_WORKERS="2")
        self.assertNotIn("No GPU is visible", text)


class WizardOffClusterTest(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.out = Path(self._tmp.name) / "config.toml"
        for patch in (mock.patch.object(initialize, "_probe", return_value=None),):
            patch.start()
            self.addCleanup(patch.stop)

    def _collect(self, *, sbatch, lmod, account=None, mail=None, home=None):
        args = mock.Mock(account=account, mail_user=mail, runs_root=None, venv_path="v")
        asked = []
        which = (lambda name: "/usr/bin/sbatch" if (sbatch and name == "sbatch") else None)
        patches = [
            mock.patch.object(initialize.shutil, "which", side_effect=which),
            mock.patch.object(initialize.Asker, "ask", autospec=True,
                              side_effect=lambda s, q, **kw: asked.append(q) or kw.get("default")),
            mock.patch.object(initialize, "ask_for_venv", return_value="/venv"),
            mock.patch.object(initialize, "quota_lines", return_value=[]),
            with_lmod() if lmod else without_lmod(),
        ]
        if home is not None:
            # After the LMOD patch, which replaces the environment wholesale.
            patches.append(mock.patch.dict(os.environ, {"HOME": str(home)}))
        for patch in patches:
            patch.start()
        try:
            values = initialize.collect(args, initialize.Asker(False, out=io.StringIO()))
        finally:
            for patch in reversed(patches):
                patch.stop()
        return values, " ".join(asked).lower()

    def test_no_slurm_means_no_account_or_mail_question(self):
        values, asked = self._collect(sbatch=False, lmod=False)
        self.assertNotIn("account", asked)
        self.assertNotIn("email", asked)
        self.assertNotIn("slurm_account", values)

    def test_a_flag_still_wins_without_slurm(self):
        """Somebody writing a cluster's config on their laptop."""
        values, _ = self._collect(sbatch=False, lmod=False, account="def-x_gpu")
        self.assertEqual(values["slurm_account"], "def-x_gpu")

    def test_slurm_still_asks_both(self):
        _, asked = self._collect(sbatch=True, lmod=True)
        self.assertIn("account", asked)
        self.assertIn("email", asked)

    def test_no_module_system_writes_empty_module_lists(self):
        """Otherwise Stage A's first act is `module load` on an Alliance
        list, and the run dies with "module: command not found"."""
        values, _ = self._collect(sbatch=False, lmod=False)
        self.assertEqual(values["modules"], [])
        self.assertEqual(values["msa_modules"], [])

    def test_a_module_system_leaves_the_committed_list_alone(self):
        values, _ = self._collect(sbatch=True, lmod=True)
        self.assertNotIn("modules", values)
        self.assertNotIn("msa_modules", values)

    def test_runs_go_under_home_where_there_is_no_scratch(self):
        home = Path(self._tmp.name) / "home"
        home.mkdir()
        values, _ = self._collect(sbatch=False, lmod=False, home=home)
        self.assertEqual(values["runs_root"], str(home / "ln3dp-runs"))

    def test_runs_go_under_scratch_where_there_is_one(self):
        home = Path(self._tmp.name) / "home"
        (home / "scratch").mkdir(parents=True)
        values, _ = self._collect(sbatch=True, lmod=True, home=home)
        self.assertEqual(values["runs_root"], str(home / "scratch" / "ln3dp-runs"))

    def test_the_file_it_writes_reads_back(self):
        """An empty list must survive to_toml and the config layer's type
        check, or the fix for one crash is another."""
        with without_lmod(), \
                mock.patch.object(initialize.shutil, "which", return_value=None):
            initialize.main(["--non-interactive", "--no-doctor", "--no-install",
                             "--output", str(self.out), "--runs-root", "/tmp/runs",
                             "--venv-path", sys.prefix])
        written = tomllib.loads(self.out.read_text())
        self.assertEqual(written["modules"], [])
        env = {k: v for k, v in os.environ.items() if not k.startswith("LN3DP_")}
        env["LN3DP_CONFIG"] = str(self.out)
        done = subprocess.run([sys.executable, "-m", "ln3d_pipeline.print_settings"],
                              cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn('MODULES=""', done.stdout)


class FindingsTest(unittest.TestCase):

    def test_no_slurm_is_reported_as_local_not_as_broken(self):
        with mock.patch.object(initialize.shutil, "which", return_value=None):
            finding = initialize.scheduler_findings()[0]
        self.assertEqual(finding.status, "none")
        self.assertIn("local executor", finding.detail)

    def test_missing_meta_farm_is_optional_where_there_is_slurm(self):
        which = lambda name: "/usr/bin/sbatch" if name == "sbatch" else None
        with mock.patch.object(initialize.shutil, "which", side_effect=which), \
                mock.patch.object(initialize, "module_available", return_value=False):
            finding = initialize.meta_farm_findings()[0]
        self.assertNotEqual(finding.status, "NOT FOUND")
        self.assertIn("plain Slurm", finding.detail)


if __name__ == "__main__":
    unittest.main()
