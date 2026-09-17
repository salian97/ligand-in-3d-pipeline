# Environment setup

Boltz-2's own installation isn't documented anywhere upstream, so this doc
covers the full, working recipe for this cluster's module system, plus a
couple of non-obvious gotchas that aren't specific to this project but are
easy to lose time to.

## Setting up the venv

Two things matter for getting RDKit and Python set up correctly, both
already reflected in `config/cluster_settings.py`'s `MODULES` list:

1. **RDKit is not a pip package here.** The wheelhouse ships a deliberate
   dummy `rdkit` wheel that refuses to install and tells you to load the
   `rdkit` module instead. Load it as an environment module *before*
   creating or activating the venv — RDKit's presence gets baked into the
   venv at creation time via the currently-loaded modules, not installed
   into it.
2. **An explicit `python/3.11.5` must be in the module-load line itself**,
   not just pulled in transitively by loading `rdkit`. The cluster's
   `virtualenv` wrapper refuses to create a venv ("Please load a Python
   module before running virtualenv") when `python/3.11.5` is only present
   as an automatically-loaded dependency of `rdkit/2024.09.6`, not loaded
   explicitly by name.

Every step below must happen in the **same shell session** — module loads
are shell state and don't persist across separate terminal/job invocations.
Each script under `slurm/*.sh` already does the full
`module load ...; source .../bin/activate` sequence every time it runs,
which is exactly what's required.

```sh
module load python/3.11.5 gcc rdkit/2024.09.6 python-build-bundle/2026a meta-farm

virtualenv --no-download ~/envs/drugbank-in-3d
source ~/envs/drugbank-in-3d/bin/activate

# Confirm rdkit is visible inside the venv before going further:
python3 -c "from rdkit import Chem; print(Chem.MolFromSmiles('CCO'))"

cd /path/to/drugbank-in-3d
pip install --no-index -r requirements.txt   # does NOT include rdkit, see requirements.txt
pip install --no-index boltz                  # confirmed available in the wheelhouse
```

`config/cluster_settings.py`'s `MODULES` and `VENV_PATH` already reflect
this exact recipe — this doc exists so the *why* behind that module list
isn't a mystery later.

### boltz's wheelhouse package is missing some of its own GPU dependencies

`cuequivariance_torch`, `cuequivariance_ops_torch_cu12`, and `triton` are
all needed by one of boltz's layers but aren't pulled in automatically by
`pip install boltz`. They're already pinned in `requirements.txt` with the
reasoning; install them the same way as everything else in that file.

### The boltz2_framework submodule is NOT pip-installable

`pip install -e ./boltz2_framework` **does not work** — that repo has no
`setup.py`/`pyproject.toml`, so pip refuses it outright ("does not appear
to be a Python project"). Also, since `boltz2-parallel-framework`'s own
repo root already contains a package subdirectory *also* named
`boltz2_framework`, and the submodule itself is checked out under that same
name, the real importable package ends up nested at
`boltz2_framework/boltz2_framework/` inside this repo.

This is handled for you already, two ways, so you shouldn't need to think
about it in normal use:
- `drugbank_pipeline/__init__.py` inserts the submodule's own root onto
  `sys.path` the moment anything imports `drugbank_pipeline` (which is
  every entry point in this project).
- `bin/submit_pipeline.sh` additionally exports `PYTHONPATH` for its two
  direct `python -m boltz2_framework.*` calls (precompute/patch MSA
  references), which don't go through `drugbank_pipeline` at all.

If you're testing something interactively and get
`ModuleNotFoundError`/`unknown location` for `boltz2_framework`, that's
this: run `export PYTHONPATH="$PWD/boltz2_framework:$PYTHONPATH"` from the
repo root first.

## Notes on testing against a real farm

- `submit.run N` (META mode) submits as a single Slurm array job, and
  `MISC/jobids` in the farm directory reliably contains that one job id —
  exactly what `prepare_farm.submit_farm()` expects. Its stdout never
  prints a job id at all, so the regex-based stdout fallback in that
  function is essentially unreachable in practice, but harmless to keep as
  a defensive fallback.
- Don't build or test any of this from a path under a temporary or
  session-scoped scratch directory outside the cluster's real shared
  filesystems. Tools that derive paths from `$SCRATCH` (including
  META-Farm's `submit.run`) need a real cluster-shared filesystem
  (`/scratch/$USER`, `/project/...`, `/home/...`); anything else is
  typically not visible to compute nodes and produces silent, confusing
  job failures with no useful error message. Relatedly, avoid reusing
  `SCRATCH` as a shell variable name for anything else in a script that
  also calls cluster tooling — it's easy to accidentally shadow the real
  `$SCRATCH` environment variable that those tools expect.
- Every stage of this pipeline (filtering/generation, MSA precompute and
  patching, META-Farm submission, the retry orchestrator, consolidation,
  and a real GPU `boltz predict` call) has been exercised end-to-end via
  `bin/submit_pipeline.sh` against a real small test CSV.
