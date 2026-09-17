"""Project-specific driver code for the drugbank-in-3d Boltz-2 pipeline,
built on top of the boltz2_framework submodule."""

import sys
from pathlib import Path

# The boltz2-parallel-framework repo's own root already contains a package
# subdirectory named boltz2_framework (the importable package itself), and
# this project's submodule is also checked out under the name
# "boltz2_framework" -- so the real package ends up double-nested at
# <repo_root>/boltz2_framework/boltz2_framework/. Running `python -m
# drugbank_pipeline.x` from <repo_root> alone is not enough to make `import
# boltz2_framework` resolve correctly; the submodule's own root also needs
# to be on sys.path. Doing it here, once, means every entry point that
# imports drugbank_pipeline gets this for free, instead of every shell
# script needing its own PYTHONPATH export (though bin/submit_pipeline.sh
# still needs one too, for its two direct `python -m boltz2_framework.*`
# calls that don't go through this package at all).
_submodule_root = Path(__file__).resolve().parent.parent / "boltz2_framework"
if _submodule_root.is_dir() and str(_submodule_root) not in sys.path:
    sys.path.insert(0, str(_submodule_root))
