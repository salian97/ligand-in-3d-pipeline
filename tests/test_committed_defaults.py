"""
What a fresh clone gets, when nothing has been configured at all.

This is the safety net under the config layer. Every setting moved from
`os.environ.get(...)` to `setting(...)` in one commit, and the whole claim
of that commit is that it changes nothing: a deployment with no config file
and no variables set must see exactly the values it saw before. A table of
literals is the only way to say that which does not re-derive the answer
from the code being tested.

It runs in a subprocess, with every `LN3DP_*` variable stripped and
`LN3DP_CONFIG` pointed at an empty file, because that is the only way to
observe a module whose constants are bound once at import -- and because
`LN3DP_CONFIG` replacing the ambient files is exactly the escape hatch this
needs. A developer with a config file in their home directory gets the same
answer here as CI does.

Asserted as one whole-dictionary comparison rather than key by key, so that
**adding a setting fails this test**. That is deliberate: a new setting has
to state what someone who has configured nothing receives, which is the
question this project keeps finding it got wrong by not asking.

    python -m unittest tests.test_committed_defaults -v
"""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Every setting as a fresh clone sees it. Derived paths are expressed as
#: the arithmetic that produces them rather than as a literal, since they
#: depend on where the clone and the home directory are.
EXPECTED = {
    # -- SLURM --
    "SLURM_ACCOUNT": "your-slurm-account",
    "MAIL_USER": "you@example.com",
    "MAIL_TYPE": "ALL",
    # -- Execution --
    "EXECUTOR": "auto",
    "MAX_FARM_JOBS": 998,
    "ARRAY_CONCURRENCY": 0,
    "LOCAL_WORKERS": 0,
    "LOCAL_GPUS": "auto",
    "GPU_SPEC": "h100:1",
    "CPUS_PER_TASK": 14,
    "MEM_PER_TASK": "250G",
    "MEM_PER_TASK_OOM_RETRY": "375G",
    "RUNTIME_STAGE_A": "0:30:00",
    "RUNTIME_FARM_JOB": "2:00:00",
    "RUNTIME_STAGE_B": "0:30:00",
    "RUNTIME_STAGE_C": "0:10:00",
    "RUNTIME_STAGE_D": "1:00:00",
    "RUNTIME_STAGE_E": "0:30:00",
    "MODULES": ["python/3.11.5", "gcc", "rdkit/2024.09.6",
                "python-build-bundle/2026a", "meta-farm"],
    "VENV_PATH": "~/envs/drugbank-in-3d",
    # -- Paths --
    "PROJECT_ROOT": REPO_ROOT,
    "RUNS_ROOT": Path.home() / "scratch" / "drugbank-in-3d-runs",
    "STATE_DIR": REPO_ROOT / "state",
    "RUN_LEDGER_PATH": REPO_ROOT / "state" / "run_ledger.csv",
    "UPLOAD_REGISTRY_PATH": REPO_ROOT / "state" / "uploaded_registry.csv",
    # -- Filtering, quota, aggregation, orchestration --
    "MAX_PROTEIN_LENGTH": 1000,
    "QUOTA_GUARD_THRESHOLD_PCT": 97,
    "OUTPUT_FORMAT": "files",
    "MATERIALIZE_INPUTS": False,
    "DEFAULT_MAX_ROUNDS": 4,
    # -- MSA --
    "MSA_SERVER_URL": "https://api.colabfold.com",
    "MSA_PRECOMPUTE_WORKERS": 8,
    "MSA_PROVIDER": "auto",
    "MSA_DATABASES": ("/cvmfs/bio.data.computecanada.ca/content/databases/"
                      "Core/colabfold_dbs/2026_03_25"),
    "MSA_MMSEQS2_VENV": "~/envs/colabfold",
    "MSA_MODULES": ["mmseqs2"],
    "RUNTIME_STAGE_MSA": "12:00:00",
    "MSA_JOB_CPUS": 16,
    "MSA_JOB_MEM": "128G",
    # -- Conformers --
    "GENERATE_CONFORMERS": True,
    "N_CONFORMERS": 10,
    "CONFORMER_SEED": 42,
    # -- Antibody docking --
    "HADDOCK3_VENV": "~/envs/haddock3",
    "PROABC2_VENV": "~/envs/proabc2",
    "PROABC2_IMAGE": "~/containers/proabc-2.sif",
    "HADDOCK3_CPUS_PER_TASK": 16,
    "HADDOCK3_MEM_PER_TASK": "32G",
    "HADDOCK3_RUNTIME": "12:00:00",
    # -- AlphaFold2 --
    "ALPHAFOLD2_VENV": "~/envs/alphafold2",
    "ALPHAFOLD2_PARAMS": "~/alphafold2_params",
    "ALPHAFOLD2_DATABASES": ("/cvmfs/bio.data.computecanada.ca/content/databases/"
                             "Core/alphafold2_dbs/2024_01"),
    "ALPHAFOLD2_CPUS_PER_TASK": 8,
    "ALPHAFOLD2_MEM_PER_TASK": "64G",
    "ALPHAFOLD2_RUNTIME": "4:00:00",
    "ALPHAFOLD2_GPU_SPEC": "h100:1",
}

#: Variables published in docs/environment.md whose names are *not* the
#: setting's own name. They were published that way and are in job scripts,
#: so they have to keep working; `setting(env=...)` is what keeps them.
PUBLISHED_SHORT_NAMES = {
    "LN3DP_HADDOCK3_CPUS": ("HADDOCK3_CPUS_PER_TASK", "4", 4),
    "LN3DP_HADDOCK3_MEM": ("HADDOCK3_MEM_PER_TASK", "8G", "8G"),
    "LN3DP_ALPHAFOLD2_CPUS": ("ALPHAFOLD2_CPUS_PER_TASK", "2", 2),
    "LN3DP_ALPHAFOLD2_MEM": ("ALPHAFOLD2_MEM_PER_TASK", "16G", "16G"),
    "LN3DP_ALPHAFOLD2_GPU": ("ALPHAFOLD2_GPU_SPEC", "h100_1g.10gb:1",
                             "h100_1g.10gb:1"),
}

_DUMP = (
    "import json;"
    "from ln3d_pipeline.config import cluster_settings as c;"
    "print(json.dumps({n: repr(getattr(c, n)) for n in dir(c) if n.isupper()}))"
)


def read_settings(extra_env=None):
    """Every setting, from a process that has been told nothing."""
    with TemporaryDirectory() as tmp:
        empty = Path(tmp) / "empty.toml"
        empty.write_text("")
        env = {k: v for k, v in os.environ.items() if not k.startswith("LN3DP_")}
        env["LN3DP_CONFIG"] = str(empty)
        env.update(extra_env or {})
        done = subprocess.run(
            [sys.executable, "-c", _DUMP],
            cwd=REPO_ROOT, env=env, capture_output=True, text=True,
        )
    if done.returncode != 0:
        raise AssertionError(f"reading the settings failed:\n{done.stderr}")
    return json.loads(done.stdout)


class CommittedDefaultsTest(unittest.TestCase):

    def test_a_fresh_clone_sees_exactly_these_values(self):
        """If this fails, either a default changed -- which is a decision
        somebody should have made on purpose -- or a setting was added
        without saying what an unconfigured deployment gets."""
        self.assertEqual(
            read_settings(),
            {name: repr(value) for name, value in EXPECTED.items()},
        )

    def test_the_placeholders_are_still_placeholders(self):
        """Stated separately from the table above because it is the thing
        that must not drift: a clone carrying one site's real account name
        is how a stranger's first run charges somebody else's allocation."""
        values = read_settings()
        self.assertEqual(values["SLURM_ACCOUNT"], repr("your-slurm-account"))
        self.assertEqual(values["MAIL_USER"], repr("you@example.com"))


class PublishedVariablesTest(unittest.TestCase):
    """docs/environment.md's table is a promise. Breaking one of these
    silently reverts a deployment to the committed sizing."""

    def test_every_published_short_name_still_works(self):
        for variable, (name, text, expected) in PUBLISHED_SHORT_NAMES.items():
            with self.subTest(variable=variable):
                values = read_settings({variable: text})
                self.assertEqual(values[name], repr(expected))

    def test_a_setting_reads_its_own_name_by_default(self):
        values = read_settings({"LN3DP_CPUS_PER_TASK": "2"})
        self.assertEqual(values["CPUS_PER_TASK"], repr(2))

    def test_the_settings_that_had_no_override_now_have_one(self):
        """The point of the phase: 19 of 50 settings could only be changed
        by editing a tracked file, and nothing short of reading the module
        said which 19."""
        for variable, name, text, expected in [
            ("LN3DP_RUNS_ROOT", "RUNS_ROOT", "/scratch/me/runs",
             Path("/scratch/me/runs")),
            ("LN3DP_STATE_DIR", "STATE_DIR", "/project/me/state",
             Path("/project/me/state")),
            ("LN3DP_MAX_PROTEIN_LENGTH", "MAX_PROTEIN_LENGTH", "500", 500),
            ("LN3DP_QUOTA_GUARD_THRESHOLD_PCT", "QUOTA_GUARD_THRESHOLD_PCT",
             "90", 90),
            ("LN3DP_MEM_PER_TASK_OOM_RETRY", "MEM_PER_TASK_OOM_RETRY",
             "500G", "500G"),
            ("LN3DP_RUNTIME_STAGE_A", "RUNTIME_STAGE_A", "1:00:00", "1:00:00"),
            ("LN3DP_RUNTIME_STAGE_C", "RUNTIME_STAGE_C", "0:20:00", "0:20:00"),
            ("LN3DP_RUNTIME_STAGE_D", "RUNTIME_STAGE_D", "2:00:00", "2:00:00"),
            ("LN3DP_RUNTIME_STAGE_E", "RUNTIME_STAGE_E", "0:45:00", "0:45:00"),
            ("LN3DP_MODULES", "MODULES", "python/3.11.5 gcc",
             ["python/3.11.5", "gcc"]),
            ("LN3DP_DEFAULT_MAX_ROUNDS", "DEFAULT_MAX_ROUNDS", "2", 2),
            ("LN3DP_MSA_SERVER_URL", "MSA_SERVER_URL", "https://msa.example",
             "https://msa.example"),
            ("LN3DP_MSA_PRECOMPUTE_WORKERS", "MSA_PRECOMPUTE_WORKERS", "4", 4),
            ("LN3DP_GENERATE_CONFORMERS", "GENERATE_CONFORMERS", "0", False),
            ("LN3DP_N_CONFORMERS", "N_CONFORMERS", "25", 25),
            ("LN3DP_CONFORMER_SEED", "CONFORMER_SEED", "7", 7),
        ]:
            with self.subTest(variable=variable):
                values = read_settings({variable: text})
                self.assertEqual(values[name], repr(expected))

    def test_moving_the_state_directory_moves_the_ledger_with_it(self):
        """RUN_LEDGER_PATH and UPLOAD_REGISTRY_PATH stay derived rather than
        becoming settings of their own: a deployment moves the state
        directory, and wants both files to follow."""
        values = read_settings({"LN3DP_STATE_DIR": "/project/me/state"})
        self.assertEqual(values["RUN_LEDGER_PATH"],
                         repr(Path("/project/me/state/run_ledger.csv")))
        self.assertEqual(values["UPLOAD_REGISTRY_PATH"],
                         repr(Path("/project/me/state/uploaded_registry.csv")))


class ShellBridgeTest(unittest.TestCase):
    """How the settings reach the scripts, which is where a config error
    would otherwise arrive disguised as something else."""

    SCRIPTS = sorted(
        [REPO_ROOT / "bin" / "submit_pipeline.sh"]
        + list((REPO_ROOT / "slurm").glob("*.sh"))
    )

    def reading_scripts(self):
        return [p for p in self.SCRIPTS if "print_settings" in p.read_text()]

    def test_every_script_checks_whether_it_could_read_the_settings(self):
        """`eval "$(cmd)"` evaluates an empty string and reports success when
        cmd fails, so a config file the pipeline cannot read would get past
        this line and fail at the next one, naming a shell variable instead
        of the file."""
        scripts = self.reading_scripts()
        self.assertTrue(scripts, "no script reads print_settings any more")
        for path in scripts:
            with self.subTest(script=path.name):
                text = path.read_text()
                self.assertNotIn(
                    'eval "$(python3 -m ln3d_pipeline.print_settings)"', text)
                self.assertIn(
                    'SETTINGS="$(python3 -m ln3d_pipeline.print_settings)" || exit 1',
                    text)

    def test_every_script_tolerates_a_site_with_no_modules(self):
        """MODULES became overridable in the same commit as this test, which
        made `LN3DP_MODULES=""` reachable for the first time. Unguarded,
        `module load` with no arguments fails under `set -e` and takes the
        script with it -- so the documented way to run without an Lmod
        system would break every stage."""
        for path in self.reading_scripts():
            with self.subTest(script=path.name):
                text = path.read_text()
                self.assertIn('if [[ -n "${MODULES:-}" ]]; then', text)


if __name__ == "__main__":
    unittest.main()
