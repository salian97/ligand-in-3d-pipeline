"""
A run uses the configuration it started with, not the one it finds later.

Every stage is a separate process that resolves its settings afresh, and a
run's stages are separated by however long the queue takes. Editing a config
file between submitting a run and its Stage D is an ordinary thing to do --
you are setting up the next run -- and it used to change the run already in
flight. Nothing warned, because nothing was wrong: every stage read the
configuration correctly, just not the same one.

Stage A writes `<run_dir>/settings.toml`; `slurm/pin_run_settings.sh` points
`LN3DP_CONFIG` at it before any later stage reads a setting. That works as a
pin rather than a suggestion only because `LN3DP_CONFIG` replaces the
ambient config files instead of merging with them -- the decision made two
commits before this one, finally earning its keep.

An individual `LN3DP_*` variable still beats the pin, which is deliberate:
it is the documented precedence and the escape hatch that matters in
practice, when a stage is resubmitted by hand with more memory.

    python -m unittest tests.test_run_pinning -v
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parents[1]
HELPER = REPO_ROOT / "slurm" / "pin_run_settings.sh"

#: Stages that operate on a run that already exists, and so must pin.
#: stage_a is deliberately absent: it is what writes the record, and
#: pinning it would be asking a file to exist before it is written.
PINNED_STAGES = [
    "stage_b_prepare_farm.sh",
    "stage_c_orchestrate.sh",
    "stage_d_consolidate.sh",
    "stage_e_upload.sh",
    "stage_msa_precompute.sh",
]


def _clean_env(**extra):
    env = {k: v for k, v in os.environ.items() if not k.startswith("LN3DP_")}
    env.update(extra)
    return env


def pin(*args, **env):
    """Source the helper as a stage does, and report what it decided."""
    script = (
        'set -euo pipefail\n'
        'source slurm/pin_run_settings.sh "$@"\n'
        'echo "PINNED=${LN3DP_CONFIG:-}"\n'
    )
    done = subprocess.run(
        ["bash", "-c", script, "--", *args],
        cwd=REPO_ROOT, env=_clean_env(**env), capture_output=True, text=True,
    )
    if done.returncode != 0:
        raise AssertionError(done.stderr)
    pinned = [l for l in done.stdout.splitlines() if l.startswith("PINNED=")][0]
    return pinned[len("PINNED="):], done.stderr


class HelperTest(unittest.TestCase):
    """Finding the run directory, in both shapes the stages use."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.run_dir = Path(self._tmp.name) / "a-run"
        self.run_dir.mkdir()
        self.record = self.run_dir / "settings.toml"
        self.record.write_text("cpus_per_task = 7\n")

    def test_a_run_directory_given_positionally(self):
        """stage_msa_precompute.sh takes it as $1."""
        pinned, _ = pin(str(self.run_dir), "colabfold")
        self.assertEqual(pinned, str(self.record))

    def test_a_run_directory_given_as_a_flag(self):
        """Stages B, C, D and E take --run-dir and forward "$@" to Python
        without ever parsing it themselves."""
        pinned, _ = pin("--run-dir", str(self.run_dir), "--max-rounds", "4")
        self.assertEqual(pinned, str(self.record))

    def test_the_flag_does_not_have_to_come_first(self):
        pinned, _ = pin("--round", "2", "--run-dir", str(self.run_dir))
        self.assertEqual(pinned, str(self.record))

    def test_a_run_with_no_record_is_left_alone(self):
        """A run started before this existed, or one whose Stage A died
        early. Those behave as they always did rather than failing."""
        older = Path(self._tmp.name) / "older-run"
        older.mkdir()
        pinned, said = pin("--run-dir", str(older))
        self.assertEqual(pinned, "")
        self.assertIn("using ambient config", said)

    def test_arguments_with_no_run_directory_are_left_alone(self):
        pinned, said = pin("--uploader", "dryrun")
        self.assertEqual(pinned, "")
        self.assertIn("no run directory", said)

    def test_it_says_what_it_pinned_so_a_job_log_records_it(self):
        _, said = pin("--run-dir", str(self.run_dir))
        self.assertIn(str(self.record), said)


class PrecedenceTest(unittest.TestCase):
    """What a pinned stage actually resolves. The point of the exercise."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)

        self.run_dir = root / "a-run"
        self.run_dir.mkdir()
        (self.run_dir / "settings.toml").write_text(
            'cpus_per_task = 7\nmem_per_task = "7G"\n')

        # The config the person has edited since submitting, as one does
        # when setting up the next run.
        self.home = root / "home"
        (self.home / "ln3dp").mkdir(parents=True)
        (self.home / "ln3dp" / "config.toml").write_text(
            'cpus_per_task = 99\nmem_per_task = "999G"\n')

    def settings(self, pinned: bool, **env):
        # `$2` rather than `python3`, which is what the real scripts say:
        # they run before `module load`, where python3 is the site's, while
        # a test must use the interpreter running it. Taking python3 here
        # made this pass alone and fail in the full suite, where another
        # test module had left a different one first on PATH.
        source = ('source slurm/pin_run_settings.sh --run-dir "$1"\n'
                  if pinned else "")
        script = (f'set -euo pipefail\n{source}'
                  f'"$2" -m ln3d_pipeline.print_settings\n')
        done = subprocess.run(
            ["bash", "-c", script, "--", str(self.run_dir), sys.executable],
            cwd=REPO_ROOT, capture_output=True, text=True,
            env=_clean_env(XDG_CONFIG_HOME=str(self.home), **env),
        )
        if done.returncode != 0:
            raise AssertionError(done.stderr)
        return dict(
            line.split("=", 1) for line in done.stdout.splitlines() if "=" in line
        )

    def test_without_the_pin_a_later_stage_follows_the_edited_config(self):
        """The failure this exists to stop, asserted so that removing the
        pin fails here rather than silently in a run."""
        values = self.settings(pinned=False)
        self.assertEqual(values["CPUS_PER_TASK"], "99")
        self.assertEqual(values["MEM_PER_TASK"], "999G")

    def test_with_the_pin_it_uses_what_the_run_recorded(self):
        values = self.settings(pinned=True)
        self.assertEqual(values["CPUS_PER_TASK"], "7")
        self.assertEqual(values["MEM_PER_TASK"], "7G")

    def test_a_variable_still_overrides_the_pin(self):
        """The escape hatch: a stage resubmitted by hand with more memory
        has to be able to say so, and that is the documented precedence."""
        values = self.settings(pinned=True, LN3DP_MEM_PER_TASK="375G")
        self.assertEqual(values["MEM_PER_TASK"], "375G")
        self.assertEqual(values["CPUS_PER_TASK"], "7", "the rest stays pinned")


class ScriptContractTest(unittest.TestCase):
    """Which scripts pin, and which must not."""

    def test_every_stage_that_works_on_an_existing_run_pins_itself(self):
        """Each script pins itself rather than relying on Slurm to export
        the variable from the submitting shell, so that a stage rerun by
        hand -- which is when a run has already gone wrong -- gets the same
        settings as the rest of its run."""
        for name in PINNED_STAGES:
            with self.subTest(script=name):
                text = (REPO_ROOT / "slurm" / name).read_text()
                self.assertIn('source slurm/pin_run_settings.sh "$@"', text)

    def test_the_pin_comes_before_anything_reads_a_setting(self):
        for name in PINNED_STAGES:
            with self.subTest(script=name):
                text = (REPO_ROOT / "slurm" / name).read_text()
                self.assertLess(
                    text.index("source slurm/pin_run_settings.sh"),
                    text.index("ln3d_pipeline.print_settings"),
                    "pinned after the settings were already read",
                )

    def test_stage_a_does_not_pin(self):
        """It is what writes the record. Pinning it would ask a file to
        exist before the thing that creates it has run."""
        text = (REPO_ROOT / "slurm" / "stage_a_generate_yamls.sh").read_text()
        self.assertNotIn("pin_run_settings", text)

    def test_submit_pipeline_pins_once_stage_a_has_written_the_record(self):
        """Covers the login-node work that follows, each piece of which is
        a fresh process, and -- since Slurm exports the submitting
        environment -- every job submitted from there."""
        text = (REPO_ROOT / "bin" / "submit_pipeline.sh").read_text()
        self.assertIn('export LN3DP_CONFIG="$RUN_DIR/settings.toml"', text)
        self.assertLess(
            text.index("stage_a.SUCCESS"),
            text.index('export LN3DP_CONFIG='),
            "pinned before Stage A could have written the record",
        )


if __name__ == "__main__":
    unittest.main()
