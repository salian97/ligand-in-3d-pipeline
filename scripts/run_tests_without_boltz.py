#!/usr/bin/env python3
"""Run the test suite the way CI runs it: with no `boltz` installed.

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

**It is not a full CI simulation.** CI also installs the rdkit, mysql and
validation extras and has neither Slurm nor meta-farm. This covers the one
difference that has actually bitten, cheaply. The rest of the pre-push
checklist is in CONTRIBUTING.md.
"""

import os
import sys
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


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    sys.meta_path.insert(0, BlockBoltz())
    # Anything already imported would bypass the finder entirely, since
    # sys.modules is consulted first.
    for name in [n for n in sys.modules if n == "boltz" or n.startswith("boltz.")]:
        del sys.modules[name]

    loader = unittest.defaultTestLoader
    suite = loader.loadTestsFromNames(argv) if argv else loader.discover("tests")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
