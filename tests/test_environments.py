"""
Tests for how connectors reach tools that cannot share our environment.

The thing actually at risk here is subtle: a separate virtualenv buys nothing
if the subprocess inherits our PYTHONPATH, because the child then finds our
packages first and the conflict comes back through the side door. Snakemake
deactivates these variables for the same reason. So the scrubbing is tested
for real -- a subprocess is launched and asked what it can see -- rather than
by inspecting a dictionary we built ourselves.
"""

import os
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.connectors import PREDICTORS, TOOLS
from ln3d_pipeline.connectors.antibody import venv_distribution_version
from ln3d_pipeline.connectors.base import (
    LEAKY_VARIABLES,
    ExecutionEnvironment,
    clean_environment,
    run_in_venv,
    venv_python,
)


class CleanEnvironmentTest(unittest.TestCase):
    def setUp(self):
        # PATH too: test_our_virtualenv_bin_is_taken_off_the_path replaces it
        # wholesale, and unrestored that left every later test in the suite
        # running with PATH=/opt/ourvenv/bin:/usr/bin:/bin -- anything
        # installed elsewhere, such as GNU parallel under /cvmfs, vanished.
        self._saved = {k: os.environ.get(k)
                       for k in ("PATH", "PYTHONPATH", "VIRTUAL_ENV", "R_LIBS")}

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_the_search_path_variables_are_dropped(self):
        os.environ["PYTHONPATH"] = "/somewhere/ours"
        os.environ["R_LIBS"] = "/somewhere/else"
        environment = clean_environment()
        for name in LEAKY_VARIABLES:
            self.assertNotIn(name, environment)

    def test_our_virtualenv_bin_is_taken_off_the_path(self):
        os.environ["VIRTUAL_ENV"] = "/opt/ourvenv"
        os.environ["PATH"] = os.pathsep.join(["/opt/ourvenv/bin", "/usr/bin", "/bin"])
        path = clean_environment()["PATH"].split(os.pathsep)
        self.assertNotIn("/opt/ourvenv/bin", path)
        self.assertIn("/usr/bin", path, "the rest of PATH survives")

    def test_extra_variables_can_be_added(self):
        self.assertEqual(clean_environment({"LN3DP_TEST": "1"})["LN3DP_TEST"], "1")

    def test_ordinary_variables_are_left_alone(self):
        self.assertIn("PATH", clean_environment())


class SubprocessIsolationTest(unittest.TestCase):
    """The real check: does a child process actually stop seeing our context?"""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.venv = Path(self._tmp.name) / "fakevenv"
        (self.venv / "bin").mkdir(parents=True)
        # A "virtualenv" that is just this interpreter under the expected name,
        # which is all run_in_venv needs to resolve a command.
        os.symlink(sys.executable, self.venv / "bin" / "python")
        self._saved_pythonpath = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = "/this/must/not/reach/the/child"

    def tearDown(self):
        if self._saved_pythonpath is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = self._saved_pythonpath
        self._tmp.cleanup()

    def test_a_child_in_another_venv_does_not_inherit_our_pythonpath(self):
        result = run_in_venv(
            self.venv,
            ["python", "-c", "import os; print(os.environ.get('PYTHONPATH', 'ABSENT'))"],
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "ABSENT")

    def test_the_child_still_runs(self):
        result = run_in_venv(self.venv, ["python", "-c", "print(2 + 2)"])
        self.assertEqual(result.stdout.strip(), "4")

    def test_venv_python_finds_an_interpreter_or_says_there_is_none(self):
        self.assertIsNotNone(venv_python(self.venv))
        self.assertIsNone(venv_python(Path(self._tmp.name) / "nothing-here"))


class VenvDistributionVersionTest(unittest.TestCase):
    """Reading another venv's package versions without running it.

    Probing must stay cheap enough for `ln3dp-doctor`; importing haddock3 is
    not cheap, so the version comes from the dist-info directory name.
    """

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.venv = Path(self._tmp.name) / "v"
        self.site = self.venv / "lib" / "python3.11" / "site-packages"
        self.site.mkdir(parents=True)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_version_is_read_from_the_dist_info_name(self):
        (self.site / "haddock3-2026.11.0.dist-info").mkdir()
        self.assertEqual(venv_distribution_version(self.venv, "haddock3"), "2026.11.0")

    def test_an_absent_package_is_none(self):
        self.assertIsNone(venv_distribution_version(self.venv, "haddock3"))


class AntibodyConnectorTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self._saved = (cluster_settings.HADDOCK3_VENV,
                       cluster_settings.PROABC2_IMAGE,
                       cluster_settings.PROABC2_VENV)

    def tearDown(self):
        (cluster_settings.HADDOCK3_VENV, cluster_settings.PROABC2_IMAGE,
         cluster_settings.PROABC2_VENV) = self._saved
        self._tmp.cleanup()

    def test_each_tool_declares_how_it_is_reached(self):
        """Both external tools conflict only on package versions, so a venv
        suffices for each: HADDOCK3 needs numpy>=2 against our 1.26, and
        ProABC-2 caps at pandas<3 against our pandas 3.

        ProABC-2 was CONTAINER until 2026-12-08, on the belief that it pinned
        TensorFlow 1.14 and Python 3.7 and that its repo was archived. That
        described v0.1.2; v1.0.1 needs Python 3.10-3.13 and no TensorFlow,
        and the repo is actively maintained.
        """
        self.assertEqual(PREDICTORS["boltz"].environment, ExecutionEnvironment.IN_PROCESS)
        self.assertEqual(PREDICTORS["haddock3"].environment, ExecutionEnvironment.VENV)
        self.assertEqual(TOOLS["proabc2"].environment, ExecutionEnvironment.VENV)

    def test_a_missing_haddock_venv_is_reported_with_the_command_to_make_one(self):
        cluster_settings.HADDOCK3_VENV = str(self.work / "absent")
        # On a cluster, stated: off one the command is `python3 -m venv`
        # (tests/test_site_guidance.py), and CI is off one.
        with mock.patch.dict(os.environ, {"LMOD_CMD": "/usr/share/lmod/lmod/libexec/lmod"}):
            state = PREDICTORS["haddock3"].availability()
        self.assertFalse(state.installed)
        self.assertIn("virtualenv", state.remedy)
        self.assertIn("numpy", state.remedy, "the reason it must be separate")

    def test_a_venv_without_haddock3_is_distinguished_from_no_venv(self):
        venv = self.work / "v"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "python").write_text("")
        cluster_settings.HADDOCK3_VENV = str(venv)

        state = PREDICTORS["haddock3"].availability()
        self.assertFalse(state.installed)
        self.assertIn("not in it", state.detail)

    def test_a_populated_venv_reports_its_version(self):
        venv = self.work / "v"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "python").write_text("")
        site = venv / "lib" / "python3.11" / "site-packages"
        site.mkdir(parents=True)
        (site / "haddock3-2026.11.0.dist-info").mkdir()
        cluster_settings.HADDOCK3_VENV = str(venv)

        state = PREDICTORS["haddock3"].availability()
        self.assertTrue(state.installed)
        self.assertEqual(state.version, "2026.11.0")

    def test_a_missing_proabc2_venv_names_git_not_pypi(self):
        """PyPI serves 0.1.2, which is the TensorFlow 1.14 / Python 3.7
        release. A remedy that said `pip install proabc-2` would install a
        package that cannot run on any Python this cluster has."""
        cluster_settings.PROABC2_VENV = str(self.work / "absent")
        cluster_settings.PROABC2_IMAGE = str(self.work / "absent.sif")
        state = TOOLS["proabc2"].availability()
        self.assertFalse(state.installed)
        self.assertIn("git+https://github.com/haddocking/proABC-2", state.remedy)
        self.assertIn("IgBLAST", state.remedy, "the one dependency with no module")

    @unittest.skipIf(shutil.which("apptainer") is None, "apptainer not on PATH")
    def test_an_already_pulled_v0_container_still_counts_as_installed(self):
        """Changing our mind about the recommended route must not tell a
        deployment that what it has on disk is missing."""
        cluster_settings.PROABC2_VENV = str(self.work / "absent")
        image = self.work / "proabc.sif"
        image.write_bytes(b"\0" * 2048)
        cluster_settings.PROABC2_IMAGE = str(image)
        state = TOOLS["proabc2"].availability()
        self.assertTrue(state.installed)
        self.assertIn("superseded", state.detail)


if __name__ == "__main__":
    unittest.main()
