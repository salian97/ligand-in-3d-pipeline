"""
The suite claims to be isolated from whoever runs it. Check that it is.

tests/__init__.py removes every `LN3DP_*` variable and points `LN3DP_CONFIG`
at an empty committed file, so that every test sees the committed defaults
and nothing else. But that file runs only when the test modules are imported
as the `tests` package -- and `python -m unittest discover -s tests`, the
command this repository documented until 2026-12-22, imports them as
top-level modules instead. So it never ran. Every full-suite run read the
developer's own `~/.config/ln3dp/config.toml`, and passed only because
nobody's config happened to set what the tests read. A workstation whose
`ln3dp-init` had written `modules = []` did, and two tests failed there that
passed everywhere else.

`-t .` makes the repository root the top level, so the modules are imported
as `tests.test_...` and the package's `__init__` runs first:

    python -m unittest discover -s tests -t .

These tests fail loudly under the old command, which is the point: a leak
that only shows on some machines is the kind that survives for weeks.
"""

import os
import unittest
from pathlib import Path

PINNED = Path(__file__).resolve().parent / "fixtures" / "no_config.toml"

HOW_TO_RUN = (
    "the suite is not isolated from your own settings. Run it as\n"
    "    python -m unittest discover -s tests -t .\n"
    "Without -t, tests/__init__.py never runs, and your ~/.config/ln3dp/config.toml\n"
    "and any LN3DP_* variable you have exported reach every test."
)


class IsolationTest(unittest.TestCase):

    def test_the_suite_is_pinned_to_the_empty_config(self):
        self.assertEqual(os.environ.get("LN3DP_CONFIG"), str(PINNED), HOW_TO_RUN)

    def test_no_setting_comes_from_the_shell(self):
        leaked = sorted(k for k in os.environ
                        if k.startswith("LN3DP_") and k != "LN3DP_CONFIG")
        self.assertEqual(leaked, [], HOW_TO_RUN)

    def test_the_settings_were_resolved_from_no_file(self):
        """What the settings module actually read, not just what the
        environment says now: a run that imported the settings before the
        pin was applied would pass the first test and fail this one."""
        from ln3d_pipeline.config import cluster_settings  # noqa: F401  (resolves)
        from ln3d_pipeline.config import sources

        self.assertEqual(sources.files_in_use(), [], HOW_TO_RUN)


if __name__ == "__main__":
    unittest.main()
