"""
docs/environment.md and the settings module describe the same thing.

A settings table maintained by hand drifts by hand. This phase exists
because the environment layer grew one variable at a time until nineteen of
fifty settings had no override and nothing short of reading the module said
which -- and the documentation had quietly stopped matching either. The
table carried a note listing what was "not yet environment-driven" that was
true when written and wrong by the time anyone read it.

So both directions are checked:

- **Every variable the docs name is real.** A documented variable that no
  setting reads is worse than an undocumented one: somebody exports it,
  nothing happens, and the run uses a value they thought they had changed.
- **Every setting is documented.** A setting nobody wrote up is one nobody
  knows they can change, which is the state this phase started from.

    python -m unittest tests.test_documented_settings -v
"""

import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS = REPO_ROOT / "docs" / "environment.md"

#: `LN3DP_*` names that are not settings and so are documented elsewhere in
#: the file: the pointer to a config file, and the two credential routes
#: that deliberately never become settings, since a config file is readable,
#: copied between machines and committed by accident.
NOT_SETTINGS = {"LN3DP_CONFIG", "LN3DP_DB_PASSWORD", "LN3DP_DB_PASSWORD_FILE"}


def documented() -> set:
    return set(re.findall(r"LN3DP_[A-Z0-9_]+", DOCS.read_text())) - NOT_SETTINGS


def declared() -> dict:
    """Every setting's environment variable, from the registry itself.

    Read from a subprocess so that whatever this test process imported
    first, or whichever config file it is pinned to, cannot change the
    answer.
    """
    script = (
        "import json;"
        "from ln3d_pipeline.config import cluster_settings;"
        "from ln3d_pipeline.config import sources;"
        "print(json.dumps({r.name: r.env for r in sources.registry()}))"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("LN3DP_")}
    done = subprocess.run([sys.executable, "-c", script],
                          cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise AssertionError(done.stderr)
    import json
    return json.loads(done.stdout)


class DocumentedSettingsTest(unittest.TestCase):

    def test_every_documented_variable_is_one_something_reads(self):
        """Worse than undocumented: somebody exports it, nothing happens,
        and the run uses a value they believe they changed."""
        real = set(declared().values())
        unread = sorted(documented() - real)
        self.assertEqual(unread, [], f"documented but read by nothing: {unread}")

    def test_every_setting_is_documented(self):
        """A setting nobody wrote up is one nobody knows they can change."""
        missing = sorted(set(declared().values()) - documented())
        self.assertEqual(missing, [], f"settings with no entry: {missing}")

    def test_the_short_names_are_documented_as_themselves(self):
        """Five variables were published before the naming rule existed.
        They keep their names, so the docs must name them, not the ones
        the rule would produce."""
        for short in ("LN3DP_HADDOCK3_CPUS", "LN3DP_HADDOCK3_MEM",
                      "LN3DP_ALPHAFOLD2_CPUS", "LN3DP_ALPHAFOLD2_MEM",
                      "LN3DP_ALPHAFOLD2_GPU"):
            with self.subTest(variable=short):
                self.assertIn(short, documented())

    def test_the_precedence_is_written_down(self):
        text = DOCS.read_text()
        for clause in ("$LN3DP_CONFIG", ".ln3dp.toml",
                       "~/.config/ln3dp/config.toml", "committed default"):
            with self.subTest(clause=clause):
                self.assertIn(clause, text)

    def test_the_docs_say_a_named_config_replaces_rather_than_merges(self):
        """The decision the whole layer turns on, and the one thing about
        it that would surprise someone."""
        self.assertIn("replaces", DOCS.read_text())


if __name__ == "__main__":
    unittest.main()
