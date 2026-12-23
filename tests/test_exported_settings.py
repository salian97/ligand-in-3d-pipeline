"""Every setting the shell branches on must reach the shell.

`bin/submit_pipeline.sh` learns the configuration by evaluating
`ln3d_pipeline.print_settings`. A setting missing from that output is not
absent -- it is *invisible*, which is worse, because the shell then falls back
to reading the raw `LN3DP_` environment variable and silently disagrees with
Python about the value.

`materialize_inputs` is the case that proved it. Set in a config file rather
than on the command line, Python materialised inputs per batch while the shell
never saw it: the MSA cache went unpacked and the patcher was pointed at a
directory that was never written. Both halves believed they were right.
"""

import re
import subprocess
import sys
import unittest
from pathlib import Path

from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.print_settings import _EXPORTED

REPO = Path(__file__).resolve().parent.parent
SHELL_SCRIPTS = sorted(
    list((REPO / "bin").glob("*.sh")) + list((REPO / "slurm").glob("*.sh"))
)

#: Not settings, so reading them raw is correct.
NOT_SETTINGS = {"LN3DP_CONFIG"}

#: Reads that are allowed to stay raw, with the reason they are harmless.
ALLOWED_RAW = {
    # Quoted back in a diagnostic so the message names what the user set.
    # Nothing branches on it: the resolved EXECUTOR is printed separately.
    "LN3DP_EXECUTOR",
}


def settings_output(env=None):
    out = subprocess.run(
        [sys.executable, "-m", "ln3d_pipeline.print_settings"],
        capture_output=True, text=True, cwd=REPO, env=env,
    )
    return out.stdout


class ExportedSettingsTest(unittest.TestCase):

    def test_materialize_inputs_is_exported(self):
        self.assertIn(
            "MATERIALIZE_INPUTS", _EXPORTED,
            "the shell branches on materialize_inputs in two places; if it is "
            "not exported, a config-file value never reaches it",
        )

    def test_no_script_branches_on_a_raw_setting_env_var(self):
        """A setting read as `$LN3DP_X` bypasses the config layer entirely."""
        offenders = []
        for path in SHELL_SCRIPTS:
            for name in set(re.findall(r'\$\{?(LN3DP_[A-Z0-9_]+)', path.read_text())):
                if name in NOT_SETTINGS or name in ALLOWED_RAW:
                    continue
                if hasattr(cluster_settings, name[len("LN3DP_"):]):
                    offenders.append(f"{path.name} reads {name}")
        self.assertEqual(
            offenders, [],
            "these read a real setting straight from the environment instead "
            f"of through print_settings: {offenders}",
        )

    def test_a_boolean_setting_prints_as_1_or_0(self):
        """The shell compares with `== "1"`. Python's str(False) is 'False',
        which is both untrue and -- being a non-empty string -- easy to
        misread as set."""
        text = settings_output()
        for line in text.splitlines():
            if "=" not in line:
                continue
            name, _, value = line.partition("=")
            if name in _EXPORTED and isinstance(getattr(cluster_settings, name, None), bool):
                with self.subTest(setting=name):
                    self.assertIn(
                        value, ("0", "1"),
                        f"{name} printed as {value!r}; the shell tests it against \"1\"",
                    )

    def test_every_exported_name_actually_exists(self):
        for name in _EXPORTED:
            with self.subTest(setting=name):
                self.assertTrue(
                    hasattr(cluster_settings, name),
                    f"_EXPORTED names {name}, which is not a setting",
                )

    def test_the_output_is_evaluable_by_a_shell(self):
        """It is consumed with `eval`, so a value the shell cannot parse takes
        the whole stage down before it starts."""
        text = settings_output()
        probe = subprocess.run(["sh", "-c", f"set -e\n{text}\n:"],
                               capture_output=True, text=True)
        self.assertEqual(
            probe.returncode, 0,
            f"print_settings output is not evaluable: {probe.stderr.strip()}",
        )


if __name__ == "__main__":
    unittest.main()
