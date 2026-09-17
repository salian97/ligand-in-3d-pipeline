# Environment setup

Neither `boltz2-parallel-framework` nor the old `03-06-2026-boltz2-run`
working directory documented Boltz-2's own installation anywhere. This has
now been built and validated (2026-09-16) against `python-build-bundle/2026a`
per this project's setup decision — the steps below are the real, working
recipe, not a plan.

## Validated recipe (python-build-bundle/2026a)

Two non-obvious gotchas made this take longer than expected, both baked
into `config/cluster_settings.py`'s `MODULES` list already:

1. **RDKit is not a pip package here.** DRAC's wheelhouse ships a
   deliberate dummy `rdkit` wheel that refuses to install and tells you to
   load the `rdkit` module instead. Load it as an environment module,
   *before* creating or activating the venv — RDKit's presence gets baked
   into the venv at creation time via the currently-loaded modules, not
   installed into it.
2. **An explicit `python/3.11.5` must be in the module-load line itself**,
   not just pulled in transitively by loading `rdkit`. DRAC's `virtualenv`
   wrapper refused to create a venv ("Please load a Python module before
   running virtualenv") when `python/3.11.5` was only present as an
   automatically-loaded dependency of `rdkit/2024.09.6`, not loaded
   explicitly by name.

Also: every step below must happen in the **same shell session** — module
loads are shell state, and don't persist across separate terminal/job
invocations. A real job script (see `slurm/*.sh`) already does the full
`module load ...; source .../bin/activate` sequence every time it runs,
which is exactly what's required.

```sh
module load python/3.11.5 gcc rdkit/2024.09.6 python-build-bundle/2026a meta-farm

virtualenv --no-download ~/projects/your-slurm-account/Serag/envs/drugbank-in-3d
source ~/projects/your-slurm-account/Serag/envs/drugbank-in-3d/bin/activate

# Confirm rdkit is visible inside the venv before going further:
python3 -c "from rdkit import Chem; print(Chem.MolFromSmiles('CCO'))"

cd /path/to/drugbank-in-3d
pip install --no-index -r requirements.txt   # does NOT include rdkit, see requirements.txt
pip install --no-index boltz                  # confirmed available in the wheelhouse, same
                                               # 2.2.1 version as the original validated venv
```

`config/cluster_settings.py`'s `MODULES` and `VENV_PATH` already reflect
this exact recipe — this doc exists so the *why* behind that module list
isn't a mystery later.

### The boltz2_framework submodule is NOT pip-installable

`pip install -e ./boltz2_framework` **does not work** — that repo has no
`setup.py`/`pyproject.toml`, so pip refuses it outright ("does not appear
to be a Python project"). Worse, since `boltz2-parallel-framework`'s own
repo root already contains a package subdirectory *also* named
`boltz2_framework`, and the submodule itself is checked out under that same
name, the real importable package ends up double-nested at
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

## Fallback: the original validated venv

If a future change to `python-build-bundle` or the wheelhouse ever breaks
this, the original production venv is still there and known to work:

```sh
module load python/3.11.5 rdkit/2024.09.6 cuda/12.9
source ~/projects/your-slurm-account/Serag/envs/boltz/bin/activate
```

(that venv already has `boltz==2.2.1+computecanada` installed, plus torch
2.7.1, pytorch_lightning, cuequivariance — the PYTHONPATH handling above is
unrelated to which venv is active, so it applies here too.)

## Validated so far (2026-09-16)

- `rdkit`, `boltz` (2.2.1, from the wheelhouse), and this project's own
  `drugbank_pipeline` + the `boltz2_framework` submodule all import
  correctly together in the new venv.
- The full test suite (`python3 -m unittest tests.test_pipeline_smoke -v`,
  from the repo root, modules/venv active) passes end-to-end against the
  real submodule and real RDKit — Stage A filtering/generation through
  Stage D consolidation and QA reporting.
- `submit.run`'s job-submission behavior was independently validated with a
  throwaway META-Farm sleep-test farm on `/scratch`: `submit.run N`
  submits as a single Slurm array job, and `MISC/jobids` reliably contains
  that one job id — exactly what `prepare_farm.submit_farm()` already
  expects. Its stdout never prints a job id at all, so the regex-based
  stdout fallback in that function is dead code in practice, but harmless
  to keep.
- **Important**: don't build or test any of this from a path under a
  coding-session-specific scratch/temp directory — `$SCRATCH`-relative
  tools like META-Farm's `submit.run` need a real cluster-shared
  filesystem (`/scratch/$USER`, `/project/...`, `/home/...`); a
  session-local `/tmp/...` path is not visible to compute nodes and
  produces silent, confusing job failures with no useful error message.

## Still to validate

Boltz's actual GPU execution (a real `boltz predict` call against a GPU
allocation, and a real end-to-end `bin/submit_pipeline.sh` run against a
small real CSV) has not yet been tested — everything above confirms the
*installation and orchestration plumbing* work; a real Slurm GPU job is the
next step before trusting this for production.
