"""
What `ln3dp-doctor` says about where each setting's value came from.

The config layer has one trap, and it is the price of `$LN3DP_CONFIG`
replacing the ambient files rather than merging with them: a key a file does
not mention falls back to a committed default rather than to the value the
person would have expected. So the defaults are not merely available on
request -- doctor lists every one of them, with its value, under a heading
that says nobody here chose them.

Two things are stronger than reporting, and both are tested here:

- **A committed placeholder is a failure, not a default.** `--strict` refuses
  one, because a run that reaches sbatch with `your-slurm-account` has
  already wasted the queue wait.
- **An unusable config file is reported, not raised.** Doctor is the command
  a person runs *because* something is wrong, so it must not be the command
  that dies with a traceback when the config is what is wrong.

Run in subprocesses because the settings are module-level constants bound
once at import: a test cannot change them in process, and the whole point is
what a differently-configured machine sees.

    python -m unittest tests.test_doctor_settings -v
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parents[1]

_SECTION = (
    "from ln3d_pipeline.doctor import settings_report;"
    "lines, never, ok = settings_report();"
    "print('\\n'.join(lines));"
    "print('NEVER_SET:' + ','.join(never));"
    "print('OK:' + str(ok))"
)


def _env(config: Path = None, **extra):
    """A shell that has been told only what the test says.

    Including which executor, because the placeholders reported depend on
    it: with no scheduler, SLURM_ACCOUNT and MAIL_USER are not needed at
    all (tests/test_site_guidance.py). These tests describe a cluster
    deployment, and `auto` on a runner with no Slurm -- GitHub's -- would
    pick `local` and quietly make them describe something else.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("LN3DP_")}
    if config is not None:
        env["LN3DP_CONFIG"] = str(config)
    env["LN3DP_EXECUTOR"] = "slurm"
    env.update(extra)
    return env


def settings_section(config=None, **extra):
    """Just the settings part, without the connector probing around it."""
    done = subprocess.run(
        [sys.executable, "-c", _SECTION],
        cwd=REPO_ROOT, env=_env(config, **extra), capture_output=True, text=True,
    )
    if done.returncode != 0:
        raise AssertionError(done.stderr)
    return done.stdout


def run_doctor(config=None, *args, **extra):
    """The whole command, for exit codes."""
    done = subprocess.run(
        [sys.executable, "-m", "ln3d_pipeline.doctor", *args],
        cwd=REPO_ROOT, env=_env(config, **extra), capture_output=True, text=True,
    )
    return done.stdout + done.stderr, done.returncode


class ConfiguredTestCase(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def config(self, text: str) -> Path:
        path = self.tmp / "deployment.toml"
        path.write_text(text)
        return path

    def rows(self, text: str, heading: str):
        """The rows under one heading, as (mark, rest) pairs."""
        wanted, collecting = [], False
        for line in text.splitlines():
            if line.startswith("  ") and heading in line:
                collecting = True
                continue
            if collecting:
                if not line.strip():
                    break
                stripped = line.strip()
                if stripped[:2] in ("ok", "!!", "--"):
                    wanted.append((stripped[:2], stripped[2:].strip()))
                elif not line.startswith("  --") and "  " not in line[:4]:
                    break
        return wanted


class ProvenanceTest(ConfiguredTestCase):

    def test_a_value_from_a_file_is_shown_with_the_file_it_came_from(self):
        path = self.config('slurm_account = "def-someone_gpu"\n')
        text = settings_section(path)
        self.assertIn("SLURM_ACCOUNT", text)
        self.assertIn("def-someone_gpu", text)
        self.assertIn("config file (deployment.toml)", text)

    def test_a_value_from_the_environment_is_shown_with_its_variable(self):
        text = settings_section(self.config(""), LN3DP_CPUS_PER_TASK="2")
        row = [line for line in text.splitlines() if "CPUS_PER_TASK " in line]
        self.assertTrue(row, text)
        self.assertIn("environment (LN3DP_CPUS_PER_TASK)", row[0])

    def test_the_files_being_read_are_named_in_full(self):
        path = self.config("cpus_per_task = 2\n")
        self.assertIn(f"reading  {path}", settings_section(path))

    def test_it_says_when_there_is_no_config_file_at_all(self):
        self.assertIn("no config file -- run `ln3dp init`",
                      settings_section(self.config("")))


class LoudDefaultsTest(ConfiguredTestCase):
    """The reason this section exists."""

    def test_every_committed_default_is_listed_with_its_value(self):
        text = settings_section(self.config('slurm_account = "def-someone"\n'))
        defaults = self.rows(text, "COMMITTED DEFAULTS")
        listed = {row.split()[0] for _, row in defaults}
        for name, value in [
            ("CPUS_PER_TASK", "14"),
            ("MEM_PER_TASK", "250G"),
            ("GPU_SPEC", "h100:1"),
            ("MAX_PROTEIN_LENGTH", "1000"),
            ("QUOTA_GUARD_THRESHOLD_PCT", "97"),
            ("OUTPUT_FORMAT", "files"),
        ]:
            with self.subTest(setting=name):
                self.assertIn(name, listed)
                row = [r for _, r in defaults if r.startswith(name + " ")][0]
                self.assertIn(value, row)

    def test_the_heading_says_nobody_chose_them(self):
        text = settings_section(self.config(""))
        self.assertIn("COMMITTED DEFAULTS", text)
        self.assertIn("nobody here chose", text)

    def test_a_setting_moves_out_of_the_defaults_once_it_is_set(self):
        """The group is the report: a value that is configured must not
        still be listed as one nobody chose."""
        plain = self.rows(settings_section(self.config("")), "COMMITTED DEFAULTS")
        self.assertTrue(any(r.startswith("CPUS_PER_TASK ") for _, r in plain))

        configured = self.rows(
            settings_section(self.config("cpus_per_task = 2\n")),
            "COMMITTED DEFAULTS")
        self.assertFalse(any(r.startswith("CPUS_PER_TASK ") for _, r in configured))

    def test_every_setting_appears_exactly_once(self):
        text = settings_section(self.config('cpus_per_task = 2\n'))
        names = [
            row.split()[0]
            for heading in ("Set for this deployment", "NEVER SET",
                            "COMMITTED DEFAULTS")
            for _, row in self.rows(text, heading)
        ]
        self.assertEqual(len(names), len(set(names)), "a setting listed twice")
        self.assertIn("SLURM_ACCOUNT", names)
        self.assertIn("ALPHAFOLD2_GPU_SPEC", names)


class NeverSetTest(ConfiguredTestCase):
    """A committed placeholder is a failure, not a default."""

    def test_the_placeholders_are_called_out_with_their_values(self):
        text = settings_section(self.config(""))
        rows = " | ".join(row for _, row in self.rows(text, "NEVER SET"))
        self.assertIn("SLURM_ACCOUNT", rows)
        self.assertIn("your-slurm-account", rows)
        self.assertIn("MAIL_USER", rows)
        self.assertIn("you@example.com", rows)

    def test_it_names_both_ways_of_setting_one(self):
        text = settings_section(self.config(""))
        self.assertIn("nothing sets slurm_account or LN3DP_SLURM_ACCOUNT", text)

    def test_setting_them_clears_the_warning(self):
        path = self.config(
            'slurm_account = "def-someone"\n'
            'mail_user = "me@example.ca"\n'
            f'venv_path = "{self.tmp}"\n'
        )
        text = settings_section(path)
        self.assertIn("NEVER_SET:\n", text)
        self.assertIn("OK:True", text)
        self.assertNotIn("NEVER SET", text)

    def test_a_virtualenv_at_the_default_path_counts_as_set_if_it_is_there(self):
        """The one placeholder whose committed value might be right by
        luck: `~/envs/drugbank-in-3d` is a plausible place to have put it,
        where `your-slurm-account` is not a plausible account. Reporting it
        as unset when the directory is sitting there would be a false alarm
        in the command whose whole job is to be trusted."""
        home = self.tmp / "home"
        (home / "envs" / "drugbank-in-3d").mkdir(parents=True)
        text = settings_section(self.config(""), HOME=str(home))
        never = " ".join(row for _, row in self.rows(text, "NEVER SET"))
        self.assertNotIn("VENV_PATH", never)
        # ...and the other two placeholders still are, so the test is not
        # passing because the whole block went missing.
        self.assertIn("SLURM_ACCOUNT", never)

    def test_a_virtualenv_that_is_not_there_is_reported(self):
        home = self.tmp / "empty-home"
        home.mkdir()
        text = settings_section(self.config(""), HOME=str(home))
        never = " ".join(row for _, row in self.rows(text, "NEVER SET"))
        self.assertIn("VENV_PATH", never)
        self.assertIn("no such directory", never)


class ExitCodeTest(ConfiguredTestCase):

    def test_strict_refuses_a_deployment_that_was_never_configured(self):
        _, code = run_doctor(self.config(""), "--strict")
        self.assertEqual(code, 1)

    def test_without_strict_it_still_exits_zero(self):
        """A report that fails is annoying to run, and this one is worth
        running when things are broken."""
        text, code = run_doctor(self.config(""))
        self.assertEqual(code, 0)
        self.assertIn("NEVER SET", text)

    def test_the_banner_is_at_the_top_where_it_cannot_be_missed(self):
        text, _ = run_doctor(self.config(""))
        head = text.splitlines()[:6]
        self.assertTrue(any("have never been set here" in line for line in head),
                        "\n".join(head))

    def test_an_unreadable_config_is_reported_rather_than_raised(self):
        path = self.config('slurm_account = "x"\nmax_protien_length = 500\n')
        text, code = run_doctor(path)
        self.assertEqual(code, 1)
        self.assertNotIn("Traceback", text)
        self.assertIn("config file cannot be used as written", text)
        self.assertIn("did you mean 'max_protein_length'", text)


if __name__ == "__main__":
    unittest.main()
