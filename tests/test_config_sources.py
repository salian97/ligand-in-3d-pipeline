"""
Where a setting's value comes from, and in what order.

The layer under `ln3dp init`. Four things here are worth more than the rest,
because each of them is a way for a run to proceed with a value nobody chose:

- **`$LN3DP_CONFIG` replaces the ambient files rather than merging with
  them**, so a config file means the same thing on any machine. The price is
  that a key it omits falls back to a committed default, which is why a path
  that does not exist is an error and why `ln3dp-doctor` reports defaults.
- **The per-clone file is found beside the clone**, not in the working
  directory, because farm jobs run with the working directory inside a
  per-case directory on scratch.
- **An unknown key is an error**, since a key with no effect is
  indistinguishable from a setting that did not work.
- **A key of the wrong type is an error**, named with its file and key.

    python -m unittest tests.test_config_sources -v
"""

import os
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from ln3d_pipeline.config import sources
from ln3d_pipeline.config.sources import ConfigError, Settings, Source

#: Every variable these tests set, cleared before each so that whoever runs
#: them does not get a different answer from CI because of their own shell.
TOUCHED = (
    "LN3DP_CONFIG", "XDG_CONFIG_HOME",
    "LN3DP_SLURM_ACCOUNT", "LN3DP_CPUS_PER_TASK", "LN3DP_MODULES",
    "LN3DP_RUNS_ROOT", "LN3DP_MATERIALIZE_INPUTS", "LN3DP_HADDOCK3_CPUS",
    "LN3DP_ODD_ONE", "LN3DP_DB_PASSWORD",
)


class ConfigTestCase(unittest.TestCase):
    """A temporary home, a temporary clone, and no inherited environment."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.home = self.tmp / "home"
        self.clone = self.tmp / "clone"
        (self.home / "ln3dp").mkdir(parents=True)
        self.clone.mkdir()

        self._saved = {name: os.environ.get(name) for name in TOUCHED}
        for name in TOUCHED:
            os.environ.pop(name, None)
        os.environ["XDG_CONFIG_HOME"] = str(self.home)

        self._root = mock.patch.object(sources, "PROJECT_ROOT", self.clone)
        self._root.start()
        self.addCleanup(self._root.stop)
        self.addCleanup(self._restore)
        self.addCleanup(self._tmp.cleanup)

        # The resolution layer keeps process-wide state -- the files it read
        # and the settings declared against them -- so a test that declares
        # its own would otherwise decide what every later test module sees.
        # It did: tests here left five fake settings in the registry, and
        # the run-record test in test_pipeline_smoke then wrote a record of
        # those instead of the real ones. Restored wholesale rather than by
        # calling reload(), which would resolve them all over again against
        # whatever the environment has been restored to by then.
        saved_registry = dict(sources.REGISTRY)
        saved_settings = sources._SETTINGS
        self.addCleanup(self._restore_globals, saved_registry, saved_settings)

    @staticmethod
    def _restore_globals(registry, settings):
        sources.REGISTRY.clear()
        sources.REGISTRY.update(registry)
        sources._SETTINGS = settings

    @staticmethod
    def only_what_this_test_declares(paths=None):
        """Re-read the files into a registry holding nothing yet.

        `reload()` deliberately re-resolves the settings already declared,
        which by the time these run means all of cluster_settings. A test
        that counts entries or reads registry()[0] has to say that it means
        an empty one, rather than relying on reload to have emptied it.
        """
        sources.REGISTRY.clear()
        return sources.reload(paths)

    def _restore(self):
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    def write_user(self, text: str) -> Path:
        path = self.home / "ln3dp" / "config.toml"
        path.write_text(text)
        return path

    def write_project(self, text: str) -> Path:
        path = self.clone / ".ln3dp.toml"
        path.write_text(text)
        return path

    def write_named(self, name: str, text: str) -> Path:
        path = self.tmp / name
        path.write_text(text)
        os.environ["LN3DP_CONFIG"] = str(path)
        return path


class PrecedenceTest(ConfigTestCase):
    """Flag > environment > config file > committed default. Flags never
    reach this module, so the lower three are what there is to prove."""

    def test_the_committed_default_when_nothing_says_otherwise(self):
        resolved = Settings().resolve("SLURM_ACCOUNT", "your-slurm-account")
        self.assertEqual(resolved.value, "your-slurm-account")
        self.assertIs(resolved.source, Source.DEFAULT)
        self.assertEqual(resolved.origin, "committed default")

    def test_a_file_beats_the_committed_default(self):
        path = self.write_user('slurm_account = "def-someone"\n')
        resolved = Settings().resolve("SLURM_ACCOUNT", "your-slurm-account")
        self.assertEqual(resolved.value, "def-someone")
        self.assertIs(resolved.source, Source.FILE)
        self.assertEqual(resolved.origin, f"config file ({path})")

    def test_the_environment_beats_a_file(self):
        self.write_user('slurm_account = "from-the-file"\n')
        os.environ["LN3DP_SLURM_ACCOUNT"] = "from-the-shell"
        resolved = Settings().resolve("SLURM_ACCOUNT", "placeholder")
        self.assertEqual(resolved.value, "from-the-shell")
        self.assertIs(resolved.source, Source.ENVIRONMENT)
        self.assertEqual(resolved.origin, "environment (LN3DP_SLURM_ACCOUNT)")

    def test_an_empty_variable_is_a_value_not_an_absence(self):
        """LN3DP_MSA_MODULES="" is the documented way to load no modules on
        a site with no module system. Treating empty as unset would quietly
        load mmseqs2 there and fail with something unrelated."""
        os.environ["LN3DP_MODULES"] = ""
        resolved = Settings().resolve("MODULES", ["mmseqs2"])
        self.assertEqual(resolved.value, [])
        self.assertIs(resolved.source, Source.ENVIRONMENT)

    def test_a_published_short_variable_name_still_works(self):
        """Several variables were published as short forms that do not match
        their setting. Renaming them now would break every deployment that
        has one in a job script."""
        os.environ["LN3DP_HADDOCK3_CPUS"] = "4"
        resolved = Settings().resolve(
            "HADDOCK3_CPUS_PER_TASK", 16, env="LN3DP_HADDOCK3_CPUS")
        self.assertEqual(resolved.value, 4)
        self.assertEqual(resolved.origin, "environment (LN3DP_HADDOCK3_CPUS)")


class WhichFilesTest(ConfigTestCase):
    """Two ambient files merged, or one explicit file instead of both."""

    def test_the_two_ambient_files_merge_key_by_key(self):
        """A project file overriding one key must not have to restate the
        rest, which is the whole difference between merging and first-wins."""
        self.write_user('slurm_account = "def-someone"\nmail_user = "me@here"\n')
        self.write_project('mail_user = "project@here"\n')
        settings = Settings()
        self.assertEqual(settings.resolve("SLURM_ACCOUNT", "x").value, "def-someone")
        self.assertEqual(settings.resolve("MAIL_USER", "x").value, "project@here")

    def test_the_clone_beats_the_user(self):
        self.write_user('cpus_per_task = 14\n')
        self.write_project('cpus_per_task = 2\n')
        self.assertEqual(Settings().resolve("CPUS_PER_TASK", 99).value, 2)

    def test_the_project_file_is_found_beside_the_clone_not_in_the_cwd(self):
        """Farm jobs run with the working directory inside a per-case
        directory on scratch, so a cwd-relative lookup would apply on the
        login node at submit time and silently not apply inside the farm."""
        self.write_project('cpus_per_task = 2\n')
        elsewhere = self.tmp / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / ".ln3dp.toml").write_text("cpus_per_task = 999\n")
        cwd = os.getcwd()
        os.chdir(elsewhere)
        try:
            self.assertEqual(Settings().resolve("CPUS_PER_TASK", 14).value, 2)
        finally:
            os.chdir(cwd)

    def test_an_explicit_file_replaces_both_ambient_ones(self):
        """The decision this layer turns on: a file named by LN3DP_CONFIG
        means the same on any machine, so what it does not say falls back to
        the committed defaults rather than to the submitting user's home."""
        self.write_user('slurm_account = "from-home"\ncpus_per_task = 14\n')
        self.write_project('mail_user = "from-the-clone"\n')
        self.write_named("job.toml", "cpus_per_task = 2\n")
        settings = Settings()
        self.assertEqual(settings.resolve("CPUS_PER_TASK", 99).value, 2)
        self.assertEqual(
            settings.resolve("SLURM_ACCOUNT", "your-slurm-account").value,
            "your-slurm-account")
        self.assertIs(
            settings.resolve("MAIL_USER", "you@example.com").source, Source.DEFAULT)

    def test_an_explicit_file_that_does_not_exist_is_an_error(self):
        """Because it replaces rather than merges, a typo in the path would
        otherwise look exactly like a working run on committed defaults."""
        os.environ["LN3DP_CONFIG"] = str(self.tmp / "typo.toml")
        with self.assertRaises(ConfigError) as caught:
            Settings()
        self.assertIn("LN3DP_CONFIG", str(caught.exception))
        self.assertIn("typo.toml", str(caught.exception))

    def test_a_missing_ambient_file_is_simply_nothing(self):
        self.assertEqual(Settings().files, [])

    def test_files_in_use_are_reported_in_merge_order(self):
        user = self.write_user("cpus_per_task = 14\n")
        project = self.write_project("cpus_per_task = 2\n")
        self.assertEqual(Settings().files, [user, project])


class RejectedFilesTest(ConfigTestCase):
    """What a file may not contain, and what it is told when it does."""

    def test_invalid_toml_names_the_file(self):
        path = self.write_user("slurm_account = \n")
        with self.assertRaises(ConfigError) as caught:
            Settings()
        self.assertIn(str(path), str(caught.exception))

    def test_tables_are_refused_with_the_rule(self):
        self.write_user('[slurm]\naccount = "def-someone"\n')
        with self.assertRaises(ConfigError) as caught:
            Settings()
        self.assertIn("flat", str(caught.exception))

    def test_a_password_is_refused_by_name(self):
        """A config file is readable, copied between machines and committed
        by accident. The database password is read from the environment, and
        saying so beats suggesting a spelling for it."""
        self.write_user('db_password = "hunter2"\n')
        with self.assertRaises(ConfigError) as caught:
            Settings()
        self.assertIn("LN3DP_DB_PASSWORD", str(caught.exception))
        self.assertNotIn("hunter2", str(caught.exception))

    def test_a_password_file_path_is_refused_too(self):
        self.write_user('db_password_file = "~/.ln3dp-db-password"\n')
        with self.assertRaises(ConfigError):
            Settings()


class TypeTest(ConfigTestCase):
    """TOML is typed, so a wrong type is a mistake the file can be held to."""

    def test_a_string_where_a_number_belongs_names_the_file_and_key(self):
        path = self.write_user('max_protein_length = "lots"\n')
        with self.assertRaises(ConfigError) as caught:
            Settings().resolve("MAX_PROTEIN_LENGTH", 1000)
        message = str(caught.exception)
        self.assertIn(str(path), message)
        self.assertIn("max_protein_length", message)
        self.assertIn("a whole number", message)

    def test_a_boolean_is_not_a_number(self):
        """bool is an int in Python, so `cpus_per_task = true` would resolve
        to one core without this."""
        self.write_user("cpus_per_task = true\n")
        with self.assertRaises(ConfigError):
            Settings().resolve("CPUS_PER_TASK", 14)

    def test_a_number_where_a_string_belongs_is_refused(self):
        self.write_user("mem_per_task = 250\n")
        with self.assertRaises(ConfigError):
            Settings().resolve("MEM_PER_TASK", "250G")

    def test_an_array_of_strings_arrives_as_a_list(self):
        self.write_user('modules = ["python/3.11.5", "gcc"]\n')
        resolved = Settings().resolve("MODULES", ["python/3.11.5"])
        self.assertEqual(resolved.value, ["python/3.11.5", "gcc"])

    def test_an_array_of_numbers_is_refused(self):
        self.write_user("modules = [1, 2]\n")
        with self.assertRaises(ConfigError):
            Settings().resolve("MODULES", ["gcc"])

    def test_a_path_setting_arrives_as_a_path_with_the_tilde_expanded(self):
        self.write_user('runs_root = "~/scratch/runs"\n')
        resolved = Settings().resolve("RUNS_ROOT", Path("/tmp/default"))
        self.assertEqual(resolved.value, Path.home() / "scratch" / "runs")

    def test_a_boolean_arrives_as_a_boolean(self):
        self.write_user("materialize_inputs = true\n")
        self.assertIs(Settings().resolve("MATERIALIZE_INPUTS", False).value, True)

    def test_the_environment_casts_by_the_shape_of_the_default(self):
        """The cast is derived, not declared: a setting whose default is 14
        wants an int from the environment and nothing else needs saying."""
        os.environ["LN3DP_CPUS_PER_TASK"] = "2"
        os.environ["LN3DP_MATERIALIZE_INPUTS"] = "yes"
        os.environ["LN3DP_RUNS_ROOT"] = "~/scratch/elsewhere"
        os.environ["LN3DP_MODULES"] = "gcc rdkit/2024.09.6"
        settings = Settings()
        self.assertEqual(settings.resolve("CPUS_PER_TASK", 14).value, 2)
        self.assertIs(settings.resolve("MATERIALIZE_INPUTS", False).value, True)
        self.assertEqual(settings.resolve("RUNS_ROOT", Path("/tmp")).value,
                         Path.home() / "scratch" / "elsewhere")
        self.assertEqual(settings.resolve("MODULES", ["gcc"]).value,
                         ["gcc", "rdkit/2024.09.6"])

    def test_an_unparseable_variable_names_the_variable(self):
        os.environ["LN3DP_CPUS_PER_TASK"] = "fourteen"
        with self.assertRaises(ConfigError) as caught:
            Settings().resolve("CPUS_PER_TASK", 14)
        self.assertIn("LN3DP_CPUS_PER_TASK", str(caught.exception))


class RegistryTest(ConfigTestCase):
    """What `ln3dp-doctor`, `ln3dp init` and the unknown-key check read."""

    def setUp(self):
        super().setUp()
        self.addCleanup(sources.reload)

    def test_declaring_a_setting_returns_its_value_and_records_it(self):
        self.only_what_this_test_declares([])
        self.assertEqual(sources.setting("CPUS_PER_TASK", 14), 14)
        self.assertEqual([r.name for r in sources.registry()], ["CPUS_PER_TASK"])

    def test_the_registry_keeps_declaration_order(self):
        self.only_what_this_test_declares([])
        sources.setting("SLURM_ACCOUNT", "x")
        sources.setting("MAIL_USER", "y")
        sources.setting("CPUS_PER_TASK", 14)
        self.assertEqual(
            [r.name for r in sources.registry()],
            ["SLURM_ACCOUNT", "MAIL_USER", "CPUS_PER_TASK"])

    def test_settings_can_be_grouped_by_where_they_came_from(self):
        path = self.write_user("cpus_per_task = 2\n")
        os.environ["LN3DP_SLURM_ACCOUNT"] = "def-someone"
        self.only_what_this_test_declares()
        sources.setting("SLURM_ACCOUNT", "your-slurm-account")
        sources.setting("CPUS_PER_TASK", 14)
        sources.setting("MAX_PROTEIN_LENGTH", 1000)
        self.assertEqual(
            [r.name for r in sources.from_source(Source.ENVIRONMENT)],
            ["SLURM_ACCOUNT"])
        self.assertEqual(
            [r.name for r in sources.from_source(Source.FILE)], ["CPUS_PER_TASK"])
        self.assertEqual(
            [r.name for r in sources.from_source(Source.DEFAULT)],
            ["MAX_PROTEIN_LENGTH"])
        self.assertEqual(sources.files_in_use(), [path])

    def test_a_placeholder_nobody_replaced_is_reported_as_unset(self):
        """Narrower than "came from the default": most defaults are
        considered values a deployment should keep. This is the committed
        stand-in no real run can use."""
        self.only_what_this_test_declares([])
        sources.setting("SLURM_ACCOUNT", "your-slurm-account", placeholder=True)
        sources.setting("MAX_PROTEIN_LENGTH", 1000)
        self.assertEqual(
            [r.name for r in sources.unset_placeholders()], ["SLURM_ACCOUNT"])

    def test_a_placeholder_that_was_set_is_not_unset(self):
        self.write_user('slurm_account = "def-someone"\n')
        self.only_what_this_test_declares()
        sources.setting("SLURM_ACCOUNT", "your-slurm-account", placeholder=True)
        self.assertEqual(sources.unset_placeholders(), [])

    def test_reloading_resolves_the_declared_settings_again(self):
        """Not "forgets them". `import cluster_settings` a second time is a
        no-op, so a cleared registry is never refilled, and whatever reads
        it next -- verify_keys, the run record, doctor's report -- finds no
        settings and says so with confidence. `ln3dp init` reloads to see
        the file it just wrote, which is exactly that situation."""
        self.only_what_this_test_declares([])
        sources.setting("CPUS_PER_TASK", 14)
        sources.setting("SLURM_ACCOUNT", "your-slurm-account", placeholder=True)

        path = self.write_user("cpus_per_task = 2\n")
        sources.reload()

        self.assertEqual([r.name for r in sources.registry()],
                         ["CPUS_PER_TASK", "SLURM_ACCOUNT"])
        values = {r.name: r.value for r in sources.registry()}
        self.assertEqual(values["CPUS_PER_TASK"], 2)
        self.assertEqual(values["SLURM_ACCOUNT"], "your-slurm-account")
        self.assertEqual(sources.files_in_use(), [path])
        self.assertEqual([r.name for r in sources.unset_placeholders()],
                         ["SLURM_ACCOUNT"])

    def test_reloading_keeps_an_irregular_cast(self):
        """The cast is carried on the registry entry for this reason: a
        setting declared with one would otherwise lose it on reload and
        resolve differently from how it was written."""
        self.only_what_this_test_declares([])
        sources.setting("ODD_ONE", "x", cast=lambda text: f"cast:{text}")
        os.environ["LN3DP_ODD_ONE"] = "value"
        sources.reload([])   # re-resolves; must not need re-declaring
        self.assertEqual(sources.registry()[0].value, "cast:value")


class UnknownKeyTest(ConfigTestCase):
    """A key with no effect is indistinguishable from a setting that did not
    work, so the first command to read the file says so."""

    def setUp(self):
        super().setUp()
        self.addCleanup(sources.reload)

    def test_an_unknown_key_raises_naming_the_file(self):
        path = self.write_user('cpus_per_task = 2\nnonsense = "x"\n')
        self.only_what_this_test_declares()
        sources.setting("CPUS_PER_TASK", 14)
        with self.assertRaises(ConfigError) as caught:
            sources.verify_keys()
        self.assertIn(str(path), str(caught.exception))
        self.assertIn("nonsense", str(caught.exception))

    def test_a_typo_suggests_the_nearest_real_key(self):
        self.write_user("max_protien_length = 500\n")
        self.only_what_this_test_declares()
        sources.setting("MAX_PROTEIN_LENGTH", 1000)
        with self.assertRaises(ConfigError) as caught:
            sources.verify_keys()
        self.assertIn("max_protein_length", str(caught.exception))

    def test_a_file_of_only_real_keys_passes(self):
        self.write_user('slurm_account = "def-someone"\ncpus_per_task = 2\n')
        self.only_what_this_test_declares()
        sources.setting("SLURM_ACCOUNT", "x")
        sources.setting("CPUS_PER_TASK", 14)
        sources.verify_keys()


class WritingTest(ConfigTestCase):
    """`ln3dp init` writes what this module reads, so the two have to agree."""

    def test_what_is_written_reads_back_as_what_went_in(self):
        values = {
            "slurm_account": "def-someone_gpu",
            "cpus_per_task": 14,
            "materialize_inputs": True,
            "modules": ["python/3.11.5", "gcc"],
            "runs_root": "/scratch/someone/runs",
        }
        self.assertEqual(tomllib.loads(sources.to_toml(values)), values)

    def test_a_quote_or_a_backslash_survives_the_round_trip(self):
        values = {"mail_user": 'a"b', "runs_root": "/tmp/a\\b"}
        self.assertEqual(tomllib.loads(sources.to_toml(values)), values)

    def test_false_is_written_as_false_not_as_zero(self):
        """bool is an int in Python, so the order of those two checks is the
        difference between `false` and `0`, and `0` would then be refused as
        the wrong type on the way back in."""
        self.assertIn(
            "materialize_inputs = false",
            sources.to_toml({"materialize_inputs": False}))

    def test_a_header_is_written_as_toml_comments(self):
        written = sources.to_toml({"cpus_per_task": 14},
                                  header="Written by ln3dp init\nEdit freely")
        self.assertTrue(written.startswith("# Written by ln3dp init\n# Edit freely\n"))
        self.assertEqual(tomllib.loads(written), {"cpus_per_task": 14})

    def test_an_empty_array_is_valid_toml(self):
        self.assertEqual(tomllib.loads(sources.to_toml({"modules": []})),
                         {"modules": []})

    def test_a_note_becomes_a_trailing_comment_and_changes_nothing(self):
        """How the run record carries provenance without ceasing to be a
        config file: TOML ignores what follows a `#`."""
        written = sources.to_toml(
            {"cpus_per_task": 14, "mem_per_task": "250G"},
            notes={"cpus_per_task": "committed default",
                   "mem_per_task": "environment (LN3DP_MEM_PER_TASK)"},
        )
        self.assertIn("# committed default", written)
        self.assertIn("# environment (LN3DP_MEM_PER_TASK)", written)
        self.assertEqual(tomllib.loads(written),
                         {"cpus_per_task": 14, "mem_per_task": "250G"})


class RunRecordTest(ConfigTestCase):
    """What a run writes down about how it was configured.

    A record rather than a log line: the question asked months later is not
    "what was the account" but "run that again", and `$LN3DP_CONFIG`
    replacing the ambient files is what makes the answer portable.
    """

    def setUp(self):
        super().setUp()
        self.addCleanup(sources.reload)

    def record(self, text="", **env):
        path = self.write_user(text) if text else None
        for name, value in env.items():
            os.environ[name] = value
        self.only_what_this_test_declares()
        sources.setting("SLURM_ACCOUNT", "your-slurm-account", placeholder=True)
        sources.setting("CPUS_PER_TASK", 14)
        sources.setting("MODULES", ["python/3.11.5", "gcc"])
        sources.setting("RUNS_ROOT", Path("/scratch/default/runs"))
        sources.setting("MATERIALIZE_INPUTS", False)
        written = sources.write_record(self.tmp / "run" / "settings.toml",
                                       title="demo-20261215")
        return written, written.read_text(), path

    def test_it_records_every_setting_with_its_value(self):
        _, text, _ = self.record('slurm_account = "def-someone"\n')
        values = tomllib.loads(text)
        self.assertEqual(values, {
            "slurm_account": "def-someone",
            "cpus_per_task": 14,
            "modules": ["python/3.11.5", "gcc"],
            "runs_root": "/scratch/default/runs",
            "materialize_inputs": False,
        })

    def test_it_records_where_each_value_came_from(self):
        _, text, _ = self.record('slurm_account = "def-someone"\n',
                                 LN3DP_CPUS_PER_TASK="2")
        self.assertIn("# config file (config.toml)", text)
        self.assertIn("# environment (LN3DP_CPUS_PER_TASK)", text)
        self.assertIn("# committed default", text)

    def test_it_names_the_files_it_read_in_full(self):
        _, text, path = self.record("cpus_per_task = 2\n")
        self.assertIn(f"# Read from {path}", text)

    def test_it_says_so_when_no_file_was_read(self):
        _, text, _ = self.record()
        self.assertIn("No config file was read", text)

    def test_it_says_how_to_re_run_from_it(self):
        written, text, _ = self.record()
        self.assertIn(f"export LN3DP_CONFIG={written}", text)

    def test_what_it_writes_restores_what_it_recorded(self):
        """The property the whole thing exists for."""
        written, _, _ = self.record('slurm_account = "def-someone"\n')

        os.environ.pop("XDG_CONFIG_HOME", None)      # a different machine,
        os.environ["LN3DP_CONFIG"] = str(written)    # with no config of its own
        sources.reload()
        self.assertEqual(
            sources.setting("SLURM_ACCOUNT", "your-slurm-account"), "def-someone")
        self.assertEqual(sources.setting("CPUS_PER_TASK", 14), 14)
        self.assertEqual(sources.setting("MODULES", ["gcc"]),
                         ["python/3.11.5", "gcc"])
        self.assertEqual(sources.setting("RUNS_ROOT", Path("/elsewhere")),
                         Path("/scratch/default/runs"))

    def test_a_value_that_came_from_the_environment_is_restored_too(self):
        """Not obvious: the environment beats a file, so a value only ever
        exported in a shell would be lost if the record did not write it as
        a value in its own right."""
        written, _, _ = self.record(LN3DP_CPUS_PER_TASK="2")
        del os.environ["LN3DP_CPUS_PER_TASK"]
        os.environ["LN3DP_CONFIG"] = str(written)
        sources.reload()
        self.assertEqual(sources.setting("CPUS_PER_TASK", 14), 2)

    def test_the_record_is_accepted_by_the_unknown_key_check(self):
        """It writes every registered key and nothing else, so reading it
        back must not trip the check that a file sets only real settings."""
        written, _, _ = self.record()
        os.environ["LN3DP_CONFIG"] = str(written)
        sources.reload()
        for name, default in [("SLURM_ACCOUNT", "x"), ("CPUS_PER_TASK", 14),
                              ("MODULES", ["gcc"]),
                              ("RUNS_ROOT", Path("/x")),
                              ("MATERIALIZE_INPUTS", False)]:
            sources.setting(name, default)
        sources.verify_keys()

    def test_no_secret_can_reach_it(self):
        """The database password is read straight from the environment and
        is not a setting, so it is not in the registry this is built from.
        Asserted rather than assumed, because the cost of being wrong is a
        password on a shared filesystem."""
        os.environ["LN3DP_DB_PASSWORD"] = "hunter2"
        self.addCleanup(os.environ.pop, "LN3DP_DB_PASSWORD", None)
        _, text, _ = self.record()
        self.assertNotIn("hunter2", text)
        self.assertNotIn("db_password", text)


if __name__ == "__main__":
    unittest.main()
