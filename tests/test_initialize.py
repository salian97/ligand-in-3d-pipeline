"""
`ln3dp-init`: the four questions, and what it refuses to answer for you.

Deploying Ln3DP somewhere new used to mean knowing which four of fifty
settings were about you, exporting three variables and editing a tracked
file. This asks instead. The parts worth testing are the ones where being
helpful would do harm:

- **It never guesses an account or an address.** A list of accounts is
  right there, and defaulting to the first would mean pressing Enter
  charges somebody else's allocation. A placeholder `ln3dp-doctor` reports
  loudly beats a plausible value nobody chose -- which is the failure the
  whole config phase is about.
- **It writes a sparse file.** Only what was answered, so that a later
  version improving a default improves it for this deployment too.
  Freezing every value is what a run's own record is for.
- **It does not clobber.** An existing config is somebody's deployment.
- **What it writes, the layer can read**: every key a real setting, every
  value where it says it is.

    python -m unittest tests.test_initialize -v
"""

import contextlib
import io
import os
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path
from typing import Optional
from tempfile import TemporaryDirectory
from unittest import mock

from ln3d_pipeline import initialize

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Real `diskusage_report` output, including both number formats it uses:
#: a `K`-suffixed count and a bare one with a trailing space.
QUOTA_REPORT = """
                            Description                Space         # of files
                   /home (user someone)        28GiB/  50GiB         220K/ 500K
                /scratch (user someone)        21GiB/1024GiB         741K/1000K
            /project (project def-someone)   1797GiB/2794GiB         464K/ 500K
         /nearline (group def-someone)        20KiB/9537GiB          66 /1025
--
On some clusters, a break down per user may be available.
"""


class QuotaParsingTest(unittest.TestCase):
    """The file count is what runs out first: a 400,000-case run is about
    1.6 million files against a million-file quota, while the space is
    nowhere near gone."""

    def test_it_reads_the_file_columns_not_the_space_ones(self):
        quotas = {q.filesystem: q for q in
                  initialize.parse_quota_report(QUOTA_REPORT)}
        self.assertEqual(quotas["/scratch"].files_used, 741_000)
        self.assertEqual(quotas["/scratch"].files_limit, 1_000_000)
        self.assertEqual(quotas["/scratch"].percent, 74)

    def test_k_is_decimal_here_not_binary(self):
        """"1000K" is the 1,000,000-file quota the Alliance documents, not
        1,024,000."""
        quotas = {q.filesystem: q for q in
                  initialize.parse_quota_report(QUOTA_REPORT)}
        self.assertEqual(quotas["/home"].files_limit, 500_000)

    def test_a_bare_count_with_no_suffix(self):
        quotas = {q.filesystem: q for q in
                  initialize.parse_quota_report(QUOTA_REPORT)}
        self.assertEqual(quotas["/nearline"].files_used, 66)
        self.assertEqual(quotas["/nearline"].files_limit, 1025)

    def test_headings_and_footnotes_are_not_quotas(self):
        self.assertEqual(
            {q.filesystem for q in initialize.parse_quota_report(QUOTA_REPORT)},
            {"/home", "/scratch", "/project", "/nearline"})

    def test_a_report_it_cannot_read_yields_nothing_rather_than_nonsense(self):
        self.assertEqual(initialize.parse_quota_report("command not found"), [])


class QuotaMatchingTest(unittest.TestCase):

    def _with_report(self, text=QUOTA_REPORT, found=True):
        done = mock.Mock(returncode=0, stdout=text)
        return (
            mock.patch.object(initialize.shutil, "which",
                              return_value="/usr/bin/diskusage_report" if found else None),
            mock.patch.object(initialize, "_probe", return_value=done),
        )

    def test_a_path_is_matched_to_the_filesystem_above_it(self):
        which, probe = self._with_report()
        with which, probe:
            quotas = initialize.quotas_for(Path("/scratch/someone/runs"))
        self.assertEqual([q.filesystem for q in quotas], ["/scratch"])

    def test_a_filesystem_with_no_quota_tool_says_so_rather_than_guessing(self):
        which, probe = self._with_report(found=False)
        with which, probe:
            self.assertEqual(initialize.quotas_for(Path("/scratch/x")), [])
        lines = []
        with mock.patch.object(initialize.shutil, "which", return_value=None):
            lines = initialize.quota_lines(Path("/scratch/x"))
        self.assertTrue(any("Check it yourself" in line for line in lines))

    def test_a_full_filesystem_is_flagged_against_the_farms_own_threshold(self):
        full = QUOTA_REPORT.replace("741K/1000K", "995K/1000K")
        which, probe = self._with_report(full)
        with which, probe:
            lines = initialize.quota_lines(Path("/scratch/someone/runs"))
        self.assertTrue(any(line.strip().startswith("!!") for line in lines), lines)
        self.assertTrue(any("deferring" in line for line in lines), lines)

    def test_a_roomy_filesystem_is_not_alarming(self):
        roomy = QUOTA_REPORT.replace("741K/1000K", "10K/1000K")
        which, probe = self._with_report(roomy)
        with which, probe:
            lines = initialize.quota_lines(Path("/scratch/someone/runs"))
        self.assertFalse(any("!!" in line for line in lines), lines)


class WizardTestCase(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.out = self.tmp / "config.toml"
        # Nothing here should consult the real machine.
        self._quiet = mock.patch.object(initialize, "_probe", return_value=None)
        self._quiet.start()
        self.addCleanup(self._quiet.stop)

    def init(self, *args, **kwargs):
        code = initialize.main(["--non-interactive", "--no-doctor",
                                "--output", str(self.out), *args], **kwargs)
        return code

    def written(self) -> dict:
        return tomllib.loads(self.out.read_text())


class WhatItWritesTest(WizardTestCase):

    def test_it_writes_only_what_it_was_told(self):
        """Sparse on purpose: a setting left out uses the committed
        default, so a later version that improves one improves it here.

        On a cluster -- with no module system, init also writes `modules =
        []`, which tests/test_site_guidance.py covers."""
        with mock.patch.dict(os.environ, {"LMOD_CMD": "/usr/bin/lmod"}):
            self.init("--account", "def-someone_gpu",
                      "--mail-user", "someone@example.ca",
                      "--runs-root", "/scratch/someone/runs",
                      "--venv-path", "/home/someone/envs/ln3dp")
        self.assertEqual(self.written(), {
            "slurm_account": "def-someone_gpu",
            "mail_user": "someone@example.ca",
            "runs_root": "/scratch/someone/runs",
            "venv_path": "/home/someone/envs/ln3dp",
        })

    def test_it_does_not_invent_an_account_or_an_address(self):
        """The one that matters. A list of accounts is right there, and
        defaulting to the first would mean Enter charges somebody else."""
        with mock.patch.object(initialize, "slurm_accounts",
                               return_value=["def-a_cpu", "def-a_gpu"]):
            self.init("--runs-root", "/scratch/someone/runs")
        written = self.written()
        self.assertNotIn("slurm_account", written)
        self.assertNotIn("mail_user", written)

    def test_what_it_writes_says_what_it_is(self):
        self.init("--account", "def-someone_gpu")
        text = self.out.read_text()
        self.assertIn("ln3dp-init", text)
        self.assertIn("LN3DP_DB_PASSWORD", text, "must warn off secrets")
        self.assertIn("committed default", text)

    def test_all_writes_every_setting(self):
        self.init("--all", "--account", "def-someone_gpu")
        written = self.written()
        self.assertEqual(written["slurm_account"], "def-someone_gpu")
        for key in ("cpus_per_task", "mem_per_task", "max_protein_length",
                    "alphafold2_gpu_spec"):
            self.assertIn(key, written)

    def test_a_dry_run_writes_nothing(self):
        code = initialize.main([
            "--non-interactive", "--no-doctor", "--dry-run",
            "--output", str(self.out), "--account", "def-someone_gpu"])
        self.assertEqual(code, 0)
        self.assertFalse(self.out.exists())

    def test_with_nothing_answered_it_writes_no_file(self):
        """Patched at `collect` rather than driven from the command line,
        because the flags cannot actually reach this: runs-root and
        venv-path both have defaults, so something is always answered. The
        guard is still worth having -- an empty config file is a deployment
        that looks configured -- but a test should not pretend the CLI can
        get there."""
        with mock.patch.object(initialize, "collect", return_value={}):
            code = self.init()
        self.assertEqual(code, 1)
        self.assertFalse(self.out.exists())


class NotClobberingTest(WizardTestCase):
    """An existing config file is somebody's deployment."""

    def test_it_refuses_to_replace_an_existing_file(self):
        self.out.write_text('slurm_account = "already-here"\n')
        code = self.init("--account", "def-someone_gpu")
        self.assertEqual(code, 1)
        self.assertEqual(self.written()["slurm_account"], "already-here")

    def test_force_replaces_it(self):
        self.out.write_text('slurm_account = "already-here"\n')
        code = self.init("--force", "--account", "def-someone_gpu")
        self.assertEqual(code, 0)
        self.assertEqual(self.written()["slurm_account"], "def-someone_gpu")


class AnsweringTest(unittest.TestCase):
    """The prompt loop, which only runs when there is somebody there."""

    def test_an_answer_that_is_not_an_address_is_asked_again(self):
        asker = initialize.Asker(interactive=True, out=mock.Mock())
        with mock.patch("builtins.input", side_effect=["not-an-address",
                                                       "someone@example.ca"]):
            answer = asker.ask("mail?", check=initialize._looks_like_mail)
        self.assertEqual(answer, "someone@example.ca")

    def test_a_number_picks_from_the_list(self):
        asker = initialize.Asker(interactive=True, out=mock.Mock())
        with mock.patch("builtins.input", return_value="2"):
            answer = asker.ask("account?", choices=["def-a_cpu", "def-a_gpu"])
        self.assertEqual(answer, "def-a_gpu")

    def test_enter_takes_the_default(self):
        asker = initialize.Asker(interactive=True, out=mock.Mock())
        with mock.patch("builtins.input", return_value=""):
            self.assertEqual(asker.ask("where?", default="/scratch"), "/scratch")

    def test_nobody_there_means_the_default_and_no_question(self):
        out = mock.Mock()
        asker = initialize.Asker(interactive=False, out=out)
        self.assertEqual(asker.ask("where?", default="/scratch"), "/scratch")
        out.write.assert_not_called()


class FinalCheckTest(WizardTestCase):
    """It ends by running ln3dp-doctor, so the first thing a new user sees
    is what works and what does not."""

    def test_a_file_written_somewhere_unusual_is_the_one_checked(self):
        """Otherwise the check at the end reports on a deployment that does
        not include what init has just written."""
        with mock.patch.object(initialize.subprocess, "run",
                               return_value=mock.Mock(returncode=0)) as ran:
            initialize.main(["--non-interactive", "--output", str(self.out),
                             "--account", "def-someone_gpu"])
        env = ran.call_args.kwargs["env"]
        self.assertEqual(env["LN3DP_CONFIG"], str(self.out))

    def test_a_file_in_its_usual_place_is_left_to_resolve_normally(self):
        """There it is picked up on its own, and resolving normally is what
        shows how a command will really behave here -- including a
        .ln3dp.toml beside the clone, which naming the file would skip."""
        usual = self.tmp / "usual.toml"
        with mock.patch.object(initialize.sources, "user_config_path",
                               return_value=usual), \
                mock.patch.object(initialize.subprocess, "run",
                                  return_value=mock.Mock(returncode=0)) as ran:
            initialize.main(["--non-interactive", "--output", str(usual),
                             "--account", "def-someone_gpu"])
        env = ran.call_args.kwargs["env"]
        # Untouched, rather than absent: the test suite exports one of its
        # own, and what matters is that init did not point it at the file
        # it just wrote.
        self.assertEqual(env.get("LN3DP_CONFIG"),
                         os.environ.get("LN3DP_CONFIG"))

    def test_an_exported_config_that_would_shadow_the_new_file_is_called_out(self):
        """LN3DP_CONFIG replaces the ambient files, so a deployment that
        has one exported will not read what init just wrote. That is the
        documented precedence working correctly and it is also exactly the
        silent shadowing this phase keeps finding, so it is said out loud."""
        usual = self.tmp / "usual.toml"
        said = io.StringIO()
        with mock.patch.object(initialize.sources, "user_config_path",
                               return_value=usual), \
                mock.patch.dict(os.environ,
                                {"LN3DP_CONFIG": "/elsewhere/other.toml"}), \
                mock.patch.object(initialize.subprocess, "run",
                                  return_value=mock.Mock(returncode=0)), \
                contextlib.redirect_stderr(said):
            initialize.main(["--non-interactive", "--output", str(usual),
                             "--account", "def-someone_gpu"])
        transcript = said.getvalue()
        self.assertIn("/elsewhere/other.toml", transcript)
        self.assertIn("replaces this file", transcript)


class VenvPlanTest(unittest.TestCase):
    """Two recipes, and RDKit decides which.

    On an Alliance cluster the wheelhouse's rdkit wheel is a deliberate
    dummy that refuses to install: RDKit comes from a module, and the
    module must be loaded *before* the virtualenv is created, because that
    is when its presence is baked in. Everywhere else it is an ordinary
    wheel and none of this applies.
    """

    def cluster_plan(self):
        with mock.patch.dict(os.environ, {"LMOD_CMD": "/usr/bin/lmod"}):
            return initialize.venv_plan(Path("/home/someone/envs/ln3dp"))

    def laptop_plan(self):
        env = {k: v for k, v in os.environ.items() if k != "LMOD_CMD"}
        with mock.patch.dict(os.environ, env, clear=True):
            return initialize.venv_plan(Path("/home/someone/envs/ln3dp"))

    def test_on_a_cluster_the_modules_load_before_the_venv_is_created(self):
        """The ordering is the whole gotcha: creating it first gives a venv
        that looks fine and cannot import rdkit."""
        commands = self.cluster_plan().commands
        module_line = next(i for i, c in enumerate(commands)
                           if c.startswith("module load"))
        create_line = next(i for i, c in enumerate(commands)
                           if "virtualenv" in c)
        self.assertLess(module_line, create_line)
        self.assertIn("rdkit", commands[module_line])

    def test_on_a_cluster_nothing_tries_to_pip_install_rdkit(self):
        """It would fail: the wheel is a dummy that refuses on purpose."""
        for command in self.cluster_plan().commands:
            self.assertNotIn("pip install rdkit", command)
            self.assertNotIn("[rdkit]", command)

    def test_on_a_cluster_it_installs_from_the_wheelhouse(self):
        self.assertTrue(all("--no-index" in c
                            for c in self.cluster_plan().commands
                            if c.startswith("pip install")))

    def test_without_a_module_system_rdkit_comes_from_pypi(self):
        commands = self.laptop_plan().commands
        self.assertTrue(any("rdkit" in c for c in commands), commands)
        self.assertFalse(any("module load" in c for c in commands), commands)
        self.assertTrue(any("-m venv" in c for c in commands), commands)

    def test_both_recipes_install_the_projects_requirements(self):
        for plan in (self.cluster_plan(), self.laptop_plan()):
            self.assertTrue(any("requirements.txt" in c for c in plan.commands))


class OfferingTest(WizardTestCase):
    """Nothing is installed without being shown first and agreed to."""

    def setUp(self):
        super().setUp()
        self.ran = []
        self._execute = mock.patch.object(
            initialize, "execute",
            side_effect=lambda plan, asker: self.ran.append(plan) or True)
        self._execute.start()
        self.addCleanup(self._execute.stop)

    def test_a_venv_that_already_exists_is_not_offered(self):
        existing = self.tmp / "already"
        (existing / "bin").mkdir(parents=True)
        self.assertFalse(initialize.offer_to_build_venv(
            str(existing), initialize.Asker(False, out=io.StringIO())))
        self.assertEqual(self.ran, [])

    def test_declining_installs_nothing(self):
        asker = initialize.Asker(True, out=io.StringIO())
        with mock.patch("builtins.input", return_value="n"):
            built = initialize.offer_to_build_venv(
                str(self.tmp / "nope"), asker)
        self.assertFalse(built)
        self.assertEqual(self.ran, [])

    def test_silence_installs_nothing(self):
        """Non-interactive is not consent: a script that forgot --yes must
        not spend ten minutes and fifteen thousand files on its own."""
        initialize.offer_to_build_venv(
            str(self.tmp / "nope"), initialize.Asker(False, out=io.StringIO()))
        self.assertEqual(self.ran, [])

    def test_agreeing_runs_the_plan_that_was_shown(self):
        asker = initialize.Asker(True, out=io.StringIO())
        with mock.patch("builtins.input", return_value="y"):
            built = initialize.offer_to_build_venv(str(self.tmp / "new"), asker)
        self.assertTrue(built)
        self.assertEqual(len(self.ran), 1)
        self.assertIn("requirements.txt", self.ran[0].as_shell())

    def test_yes_approves_in_advance(self):
        self.init("--yes", "--account", "def-someone_gpu",
                  "--venv-path", str(self.tmp / "new"))
        self.assertTrue(any("virtualenv" in p.as_shell() or "-m venv" in p.as_shell()
                            for p in self.ran), self.ran)

    def test_no_install_offers_nothing_at_all(self):
        self.init("--no-install", "--yes", "--account", "def-someone_gpu",
                  "--venv-path", str(self.tmp / "new"))
        self.assertEqual(self.ran, [])

    def test_confirm_defaults_to_no(self):
        """Every caller is about to install something: minutes of work and
        thousands of files. Enter should not start that."""
        asker = initialize.Asker(True, out=io.StringIO())
        with mock.patch("builtins.input", return_value=""):
            self.assertFalse(asker.confirm("install?"))


class ChoosingAVenvTest(unittest.TestCase):
    """The question is shaped by what is actually on the machine.

    It used to ask for a path and say the path had to exist already --
    which stopped being true once this command could build one, and left
    blank meaning "configure no virtualenv at all" while reading as "never
    mind". Someone pressing Enter got a config with no venv_path, and
    nothing was built, because there was no path to build at.
    """

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def make_venv(self, name: str) -> Path:
        path = self.tmp / name
        (path / "bin").mkdir(parents=True)
        (path / "bin" / "activate").write_text("")
        return path

    def ask_with(self, found, suggested):
        asked = {}

        def record(self_, question, default=None, choices=None, labels=None,
                   check=None):
            asked.update(question=question, default=default,
                         choices=choices, labels=labels)
            return default

        with mock.patch.object(initialize, "existing_venvs", return_value=found), \
                mock.patch.object(initialize, "default_venv_path",
                                  return_value=suggested), \
                mock.patch.object(initialize.Asker, "ask", autospec=True,
                                  side_effect=record):
            answer = initialize.ask_for_venv(
                mock.Mock(venv_path=None),
                initialize.Asker(True, out=io.StringIO()))
        return answer, asked

    def test_an_existing_virtualenv_is_offered_first_and_is_the_default(self):
        existing = self.make_venv("already")
        answer, asked = self.ask_with([existing], self.tmp / "new")
        self.assertEqual(answer, str(existing))
        self.assertEqual(asked["default"], str(existing))
        self.assertIn("exists", asked["labels"][0])

    def test_with_none_the_default_is_a_path_it_offers_to_build(self):
        suggested = self.tmp / "would-build"
        answer, asked = self.ask_with([], suggested)
        self.assertEqual(answer, str(suggested))
        self.assertIn("not there yet", asked["labels"][0])

    def test_blank_always_yields_a_path(self):
        """The regression: pressing Enter must never mean "no virtualenv at
        all", because nothing downstream can build what was never named."""
        for found in ([self.make_venv("one")], []):
            with self.subTest(found=bool(found)):
                answer, _ = self.ask_with(found, self.tmp / "new")
                self.assertTrue(answer)

    def test_the_label_is_shown_but_the_path_is_what_is_returned(self):
        existing = self.make_venv("already")
        _, asked = self.ask_with([existing], self.tmp / "new")
        self.assertEqual(asked["choices"][0], str(existing))
        self.assertNotIn("exists", asked["choices"][0])

    def found_in(self, home: Path, prefix: Optional[str] = None,
                 tools=None, **env):
        """existing_venvs() against a machine the test controls.

        `sys.prefix` has to be neutralised along with the environment:
        these tests run inside a virtualenv themselves, so the detection
        added for console scripts would otherwise find the real one and
        every expected list would be off by it.
        """
        cleared = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        cleared.update(env)
        with mock.patch.object(initialize.Path, "home", return_value=home), \
                mock.patch.dict(os.environ, cleared, clear=True), \
                mock.patch.object(initialize.sys, "base_prefix", "/usr"), \
                mock.patch.object(initialize.sys, "prefix",
                                  prefix if prefix else "/usr"), \
                mock.patch.object(initialize, "default_venv_path",
                                  return_value=home / "absent"), \
                mock.patch.object(initialize, "tool_venvs",
                                  return_value=tools or set()), \
                mock.patch.object(initialize, "_repo_root",
                                  return_value=home / "repo"):
            return initialize.existing_venvs()

    def test_the_active_virtualenv_counts_as_one(self):
        active = self.make_venv("active")
        self.assertEqual(self.found_in(self.tmp, VIRTUAL_ENV=str(active)),
                         [active])

    def test_a_directory_that_is_not_a_virtualenv_is_not_one(self):
        plain = self.tmp / "just-a-dir"
        plain.mkdir()
        self.assertEqual(self.found_in(self.tmp, VIRTUAL_ENV=str(plain)), [])

    def test_the_interpreter_being_run_counts_even_with_no_variable(self):
        """A console script runs the virtualenv's own python and sets no
        VIRTUAL_ENV, so looking only at the variable misses the obvious
        case of being run from inside the thing being asked about."""
        active = self.make_venv("by-prefix")
        self.assertIn(active, self.found_in(self.tmp, prefix=str(active)))

    def test_it_looks_where_virtualenvs_conventionally_live(self):
        """Looking only at $VIRTUAL_ENV and the configured path is close to
        circular -- the configured path being right is what is being
        established. Run without activating one, that reported nothing on
        a machine with six."""
        home = self.tmp / "home"
        for relative in ("envs/one", "venvs/two", ".venvs/three",
                         "projects/def-group/someone/envs/four"):
            path = home / relative
            (path / "bin").mkdir(parents=True)
            (path / "bin" / "activate").write_text("")
        found = {p.name for p in self.found_in(home)}
        self.assertEqual(found, {"one", "two", "three", "four"})

    def test_a_group_directory_is_not_assumed_to_be_named_for_you(self):
        """The case that prompted all this: on a cluster the group's
        directory is often named for whoever set it up."""
        home = self.tmp / "home"
        theirs = home / "projects" / "def-group" / "SomebodyElse" / "envs" / "shared"
        (theirs / "bin").mkdir(parents=True)
        (theirs / "bin" / "activate").write_text("")
        self.assertEqual(self.found_in(home), [theirs])

    def test_one_with_the_pipelines_packages_is_offered_before_one_without(self):
        home = self.tmp / "home"
        for name, ready in (("empty", False), ("ready", True)):
            path = home / "envs" / name
            (path / "bin").mkdir(parents=True)
            (path / "bin" / "activate").write_text("")
            if ready:
                (path / "lib" / "python3.11" / "site-packages" / "boltz").mkdir(
                    parents=True)
        self.assertEqual([p.name for p in self.found_in(home)],
                         ["ready", "empty"])

    def test_the_same_virtualenv_by_two_paths_is_listed_once(self):
        """On a cluster the same one is reachable as both
        ~/projects/<group>/<user>/envs/x and /project/<id>/<user>/envs/x."""
        home = self.tmp / "home"
        real = home / "envs" / "real"
        (real / "bin").mkdir(parents=True)
        (real / "bin" / "activate").write_text("")
        (home / "venvs").mkdir(parents=True)
        (home / "venvs" / "link").symlink_to(real)
        self.assertEqual(len(self.found_in(home)), 1)

    def test_the_per_tool_virtualenvs_are_never_offered(self):
        """HADDOCK3's exists because it needs numpy 2 while Boltz-2 needs
        1.26. Offering it as the virtualenv every job sources would be
        offering the one choice guaranteed to break the GPU stage."""
        home = self.tmp / "home"
        haddock = home / "envs" / "haddock3"
        (haddock / "bin").mkdir(parents=True)
        (haddock / "bin" / "activate").write_text("")
        self.assertEqual(self.found_in(home, tools={haddock.resolve()}), [])

    def test_finding_none_says_where_it_looked(self):
        """"None found" from a search of two places reads as "you have
        none", which is a different claim."""
        _, asked = self.ask_with([], self.tmp / "new")
        self.assertIn("Found none in:", asked["question"])
        self.assertIn("~/envs/*", asked["question"])


class RebuildingTest(WizardTestCase):
    """Replacing a virtualenv deletes a directory somebody may be using."""

    def setUp(self):
        super().setUp()
        self.ran = []
        self._execute = mock.patch.object(
            initialize, "execute",
            side_effect=lambda plan, asker: self.ran.append(plan) or True)
        self._execute.start()
        self.addCleanup(self._execute.stop)
        self.venv = self.tmp / "env"
        (self.venv / "bin").mkdir(parents=True)
        (self.venv / "bin" / "activate").write_text("")

    def test_an_existing_one_is_used_not_quietly_rebuilt(self):
        said = io.StringIO()
        built = initialize.offer_to_build_venv(
            str(self.venv), initialize.Asker(False, out=said))
        self.assertFalse(built)
        self.assertEqual(self.ran, [])
        self.assertIn("--rebuild-venv", said.getvalue())
        self.assertTrue((self.venv / "bin" / "activate").exists())

    def test_rebuilding_asks_first_and_declining_deletes_nothing(self):
        asker = initialize.Asker(True, out=io.StringIO())
        with mock.patch("builtins.input", return_value="n"):
            built = initialize.offer_to_build_venv(
                str(self.venv), asker, rebuild=True)
        self.assertFalse(built)
        self.assertEqual(self.ran, [])
        self.assertTrue((self.venv / "bin" / "activate").exists())

    def test_rebuilding_is_not_approved_by_yes_alone(self):
        """--yes approves building something that is not there. Deleting a
        virtualenv that is deserves its own answer."""
        said = io.StringIO()
        built = initialize.offer_to_build_venv(
            str(self.venv), initialize.Asker(False, out=said), approved=True)
        self.assertFalse(built)
        self.assertTrue((self.venv / "bin" / "activate").exists())

    def test_agreeing_removes_it_and_builds_again(self):
        asker = initialize.Asker(True, out=io.StringIO())
        with mock.patch("builtins.input", return_value="y"):
            built = initialize.offer_to_build_venv(
                str(self.venv), asker, rebuild=True)
        self.assertTrue(built)
        self.assertEqual(len(self.ran), 1)
        self.assertFalse((self.venv / "bin" / "activate").exists())

    def test_a_path_that_is_not_a_virtualenv_is_left_alone(self):
        occupied = self.tmp / "occupied"
        occupied.mkdir()
        (occupied / "important.txt").write_text("not mine to delete")
        said = io.StringIO()
        built = initialize.offer_to_build_venv(
            str(occupied), initialize.Asker(False, out=said),
            approved=True, rebuild=True)
        self.assertFalse(built)
        self.assertEqual(self.ran, [])
        self.assertTrue((occupied / "important.txt").exists())


class AskingBeforeRefusingTest(WizardTestCase):

    def test_an_existing_config_is_refused_before_any_question(self):
        """Refusing at the end means four answers were collected and thrown
        away, and they have to be retyped to find out what else was wrong."""
        self.out.write_text('slurm_account = "already-here"\n')
        with mock.patch.object(initialize, "collect") as collect:
            code = initialize.main(["--output", str(self.out)])
        self.assertEqual(code, 1)
        collect.assert_not_called()

    def test_a_dry_run_still_works_with_a_config_already_there(self):
        self.out.write_text('slurm_account = "already-here"\n')
        with mock.patch.object(initialize, "_probe", return_value=None):
            code = initialize.main([
                "--non-interactive", "--no-doctor", "--dry-run",
                "--output", str(self.out), "--account", "def-someone_gpu"])
        self.assertEqual(code, 0)
        self.assertEqual(self.out.read_text(), 'slurm_account = "already-here"\n')


class BrokenConfigTest(unittest.TestCase):
    """`ln3dp-init --force` is what someone reaches for *because* their
    config file is broken, so nothing on its path may depend on that file
    being readable."""

    def unreadable(self):
        return mock.patch.object(
            initialize, "_settings", return_value=None)

    def test_it_still_knows_where_to_suggest_building_one(self):
        with self.unreadable():
            self.assertTrue(str(initialize.default_venv_path()))

    def test_it_still_has_a_quota_threshold(self):
        with self.unreadable():
            self.assertEqual(initialize._quota_threshold(), 97)

    def test_it_can_still_describe_a_build(self):
        with self.unreadable(), \
                mock.patch.dict(os.environ, {"LMOD_CMD": "/usr/bin/lmod"}):
            plan = initialize.venv_plan(Path("/tmp/somewhere"))
        self.assertTrue(any("module load" in c for c in plan.commands))

    def test_it_offers_no_tool_venvs_rather_than_failing(self):
        with self.unreadable():
            self.assertEqual(initialize.tool_venvs(), set())


class ExtrasTest(unittest.TestCase):

    def test_they_go_into_the_projects_venv_when_there_is_one(self):
        with TemporaryDirectory() as tmp:
            venv = Path(tmp) / "env"
            (venv / "bin").mkdir(parents=True)
            plan = initialize.extras_plan(["validation"], venv)
        self.assertIn(f"{venv}/bin/pip install", plan.as_shell())

    def test_otherwise_into_the_interpreter_that_is_running(self):
        plan = initialize.extras_plan(["validation", "mysql"], None)
        self.assertIn(sys.executable, plan.as_shell())
        self.assertIn("ln3d-pipeline[validation,mysql]", plan.as_shell())

    def test_only_things_pip_can_actually_install_are_offered(self):
        """A connector needing a virtualenv of its own, a container or a
        3.8 GB download is not something to install behind one `y`, so
        ln3dp-doctor prints those commands instead."""
        plan = initialize.extras_plan(initialize.missing_extras() or ["mysql"])
        for excluded in ("proabc-2", "colabfold", "alphafold", "git+"):
            self.assertNotIn(excluded, plan.as_shell())


class PromptWordingTest(unittest.TestCase):

    def setUp(self):
        # Like WizardTestCase: collect() asks sacctmgr for accounts and
        # diskusage_report for quotas, and a unit test must not.
        quiet = mock.patch.object(initialize, "_probe", return_value=None)
        quiet.start()
        self.addCleanup(quiet.stop)
        # And a machine with Slurm, stated rather than assumed. The mail
        # question is only asked where there is a scheduler to send mail,
        # so on a runner with no sbatch -- GitHub's -- this test used to
        # find no question at all and fail, while passing on the cluster.
        real_which = initialize.shutil.which
        slurm = mock.patch.object(
            initialize.shutil, "which",
            side_effect=lambda name, *a, **kw:
                "/usr/bin/sbatch" if name == "sbatch" else real_which(name, *a, **kw))
        slurm.start()
        self.addCleanup(slurm.stop)

    def test_the_mail_question_says_it_wants_an_email_address(self):
        asked = []
        asker = initialize.Asker(True, out=io.StringIO())
        with mock.patch.object(initialize.Asker, "ask",
                               autospec=True,
                               side_effect=lambda s, q, **kw: asked.append(q)):
            initialize.collect(
                mock.Mock(account="a", mail_user=None, runs_root="r",
                          venv_path="v"), asker)
        question = " ".join(asked).lower()
        self.assertIn("email address", question)
        self.assertIn("notification", question)


class ReadBackTest(unittest.TestCase):
    """What init writes, the config layer reads. Run in a subprocess so the
    answer does not depend on what this process imported first."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.out = Path(self._tmp.name) / "config.toml"
        # Nothing here should consult the real machine either -- these ran
        # sacctmgr and diskusage_report for real, unnoticed while another
        # test's PATH leak hid both tools from the rest of the suite.
        quiet = mock.patch.object(initialize, "_probe", return_value=None)
        quiet.start()
        self.addCleanup(quiet.stop)

    def test_the_file_it_writes_configures_a_deployment(self):
        initialize.main([
            "--non-interactive", "--no-doctor", "--output", str(self.out),
            "--account", "def-someone_gpu", "--mail-user", "someone@example.ca",
            "--runs-root", "/scratch/someone/runs"])

        env = {k: v for k, v in os.environ.items() if not k.startswith("LN3DP_")}
        env["LN3DP_CONFIG"] = str(self.out)
        done = subprocess.run(
            [sys.executable, "-m", "ln3d_pipeline.print_settings"],
            cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        values = dict(line.split("=", 1)
                      for line in done.stdout.splitlines() if "=" in line)
        self.assertEqual(values["SLURM_ACCOUNT"], "def-someone_gpu")
        self.assertEqual(values["MAIL_USER"], "someone@example.ca")

    def test_every_key_it_writes_is_a_real_setting(self):
        """`--all` is the strongest form: if any key it emits were not a
        setting, verify_keys would reject the file it just wrote."""
        initialize.main([
            "--non-interactive", "--no-doctor", "--all",
            "--output", str(self.out), "--account", "def-someone_gpu"])

        env = {k: v for k, v in os.environ.items() if not k.startswith("LN3DP_")}
        env["LN3DP_CONFIG"] = str(self.out)
        done = subprocess.run(
            [sys.executable, "-c",
             "from ln3d_pipeline.config import cluster_settings; print('ok')"],
            cwd=REPO_ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
