#!/usr/bin/env python3
"""Run the test suite the way CI runs it: with no `boltz` installed, and
no cluster.

Boltz-2 is installed separately rather than declared as a dependency --
from the Alliance wheelhouse on a cluster, see docs/environment.md -- so
`pyproject.toml` does not list it and GitHub Actions does not have it. On
this cluster it is in the project venv and every test imports happily.
That asymmetry is a trap: a test that reaches for boltz passes locally,
fails in CI, and does so on a public mirror after the work has landed,
where nobody is watching.

It has been sprung once. The Phase 21 merge added three `import boltz.main`
calls to tests/test_msa_provider.py to patch `compute_msa`; five tests
errored on the mirror's first build and the badge went red. The fix was to
plant a stand-in module in `sys.modules` instead (`fake_boltz` in that
file), which works because the provider imports `compute_msa` lazily inside
the call -- for exactly this reason.

So run this before pushing anything that touches the MSA providers, the
connectors, or any test that mocks a Boltz call:

    cd <repository root>
    python scripts/run_tests_without_boltz.py              # whole suite
    python scripts/run_tests_without_boltz.py tests.test_msa_provider

It blocks the import at the finder level rather than uninstalling anything,
so it is safe to run inside the real venv and changes nothing on disk.
Exit status is the suite's: 0 if everything passed.

## And with no cluster

The second difference that has bitten, on the Phase 23 merge: GitHub's
runner has no Slurm, no Lmod and no `~/scratch`, and code that now asks
those questions -- `ln3dp-init` skips the account and mail prompts where
there is no `sbatch` -- met a test that had silently assumed the answers.
Green here, red on the mirror. So before running anything this also hides
the cluster from the suite (`hide_the_cluster`):

* every PATH directory holding a scheduler or cluster tool is dropped --
  Slurm's, META-Farm's, `diskusage_report`'s;
* LMOD_CMD, CC_CLUSTER, every SLURM_* variable, the exported `module`
  shell functions and BASH_ENV are removed, so a child shell has no module
  system -- BASH_ENV especially: Lmod points it at its own init script, so
  every non-interactive bash a test starts would set LMOD_CMD up again;
* HOME becomes an empty temporary directory: no `~/scratch`, and no
  `~/.config/ln3dp/config.toml` of anybody's.

What it cannot hide: tools that live in /usr/bin beside bash itself
(`nvidia-smi` on Nibi's login nodes), and Python packages, which still come
from this venv rather than from PyPI. Tests that care about GPUs fake them.
The rest of the pre-push checklist is in CONTRIBUTING.md.
"""

import os
import shutil
import sys
import tempfile
import unittest

#: Imported for its side effect: a test run must resolve `ln3d_pipeline`
#: and `tests` from the checkout, exactly as `python -m unittest` does.
#: Running a script instead puts *this* file's directory first, which would
#: otherwise shadow nothing useful and find nothing wanted.
sys.path.insert(0, os.getcwd())


class BlockBoltz:
    """A meta-path finder that refuses one package.

    Raising rather than returning None is deliberate: returning None means
    "I cannot find this, ask the next finder", which the real boltz install
    would then answer. Raising is what a missing package looks like to the
    code under test.
    """

    def find_spec(self, name, path=None, target=None):
        if name == "boltz" or name.startswith("boltz."):
            raise ModuleNotFoundError(f"No module named {name!r}")
        return None


#: Anything whose presence says "this is a cluster". A directory on PATH
#: holding one of these is dropped whole.
CLUSTER_TOOLS = ("sbatch", "squeue", "sacctmgr", "scontrol", "submit.run",
                 "diskusage_report")

#: Never dropped, whatever they hold: without them there is no bash.
ESSENTIAL_DIRS = {"/bin", "/usr/bin", "/usr/local/bin"}


def hide_the_cluster(home: str) -> list:
    """Make this process look like a machine with no cluster: see the
    module docstring. Returns the PATH directories it dropped."""
    kept, dropped = [], []
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        clustered = entry and entry.rstrip("/") not in ESSENTIAL_DIRS and any(
            os.path.exists(os.path.join(entry, tool)) for tool in CLUSTER_TOOLS)
        (dropped if clustered else kept).append(entry)
    os.environ["PATH"] = os.pathsep.join(kept)
    for name in list(os.environ):
        if (name in ("LMOD_CMD", "CC_CLUSTER", "BASH_ENV") or name.startswith("SLURM_")
                or name.startswith("BASH_FUNC_")):
            del os.environ[name]
    os.environ["HOME"] = home
    return dropped


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    home = tempfile.mkdtemp(prefix="ln3dp-ci-home-")
    dropped = hide_the_cluster(home)
    still_here = [tool for tool in CLUSTER_TOOLS if shutil.which(tool)]
    print(f"[ci] no Boltz; no cluster (dropped {len(dropped)} PATH entries; "
          f"HOME={home})" + (f"; STILL VISIBLE: {still_here}" if still_here else ""),
          file=sys.stderr)

    sys.meta_path.insert(0, BlockBoltz())
    # Anything already imported would bypass the finder entirely, since
    # sys.modules is consulted first.
    for name in [n for n in sys.modules if n == "boltz" or n.startswith("boltz.")]:
        del sys.modules[name]

    loader = unittest.defaultTestLoader
    # top_level_dir: import the modules as the `tests` package, so that
    # tests/__init__.py -- which isolates the suite -- runs, as with `-t .`.
    suite = (loader.loadTestsFromNames(argv) if argv
             else loader.discover("tests", top_level_dir=os.getcwd()))
    try:
        result = unittest.TextTestRunner(verbosity=1).run(suite)
    finally:
        shutil.rmtree(home, ignore_errors=True)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
