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
        self._saved = {k: os.environ.get(k) for k in ("PYTHONPATH", "VIRTUAL_ENV", "R_LIBS")}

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
        self._saved = (cluster_settings.HADDOCK3_VENV, cluster_settings.PROABC2_IMAGE)

    def tearDown(self):
        cluster_settings.HADDOCK3_VENV, cluster_settings.PROABC2_IMAGE = self._saved
        self._tmp.cleanup()

    def test_each_tool_declares_how_it_is_reached(self):
        """The distinction that matters: HADDOCK3's conflict is only about
        package versions, so a venv suffices. ProABC-2 pins Python 3.7, which
        no venv can supply on a cluster that has no Python 3.7."""
        self.assertEqual(PREDICTORS["boltz"].environment, ExecutionEnvironment.IN_PROCESS)
        self.assertEqual(PREDICTORS["haddock3"].environment, ExecutionEnvironment.VENV)
        self.assertEqual(TOOLS["proabc2"].environment, ExecutionEnvironment.CONTAINER)

    def test_a_missing_haddock_venv_is_reported_with_the_command_to_make_one(self):
        cluster_settings.HADDOCK3_VENV = str(self.work / "absent")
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

    def test_a_missing_container_explains_why_a_venv_would_not_do(self):
        cluster_settings.PROABC2_IMAGE = str(self.work / "absent.sif")
        state = TOOLS["proabc2"].availability()
        self.assertFalse(state.installed)
        self.assertIn("apptainer pull", state.remedy)
        self.assertIn("3.7", state.remedy, "the reason a container is the only route")

    @unittest.skipIf(shutil.which("apptainer") is None, "apptainer not on PATH")
    def test_a_present_image_is_reported(self):
        image = self.work / "proabc.sif"
        image.write_bytes(b"\0" * 2048)
        cluster_settings.PROABC2_IMAGE = str(image)
        self.assertTrue(TOOLS["proabc2"].availability().installed)


if __name__ == "__main__":
    unittest.main()
