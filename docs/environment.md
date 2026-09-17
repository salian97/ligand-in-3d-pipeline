# Environment setup

Neither `boltz2-parallel-framework` nor the old `03-06-2026-boltz2-run`
working directory documents Boltz-2's own installation anywhere — this was
a real gap found while building this project. What follows is what's known
to work, reconstructed from the venv path and modules the original
production run actually used.

## Option A: reuse the existing validated venv (lowest risk)

The original `03-06-2026-boltz2-run` farm ran successfully at scale against:

```sh
module load python/3.11.5 rdkit/2024.09.6 cuda/12.9
source ~/projects/your-slurm-account/Serag/envs/boltz/bin/activate
```

This venv already has a working Boltz-2 install (model checkpoints cached
under `~/.boltz/`). If this pipeline's own module set
(`python-build-bundle/2026a`, see below) turns out not to work cleanly with
Boltz-2/RDKit/CUDA, fall back to this combination — update
`config/cluster_settings.py`'s `MODULES` and `VENV_PATH` accordingly.

## Option B: python-build-bundle/2026a (this project's default)

Per this project's setup decision, standardize on the newer bundle already
used by `arabidopsis-aug-2026`:

```sh
module load python-build-bundle/2026a
virtualenv --no-download ~/projects/your-slurm-account/Serag/envs/drugbank-in-3d
source ~/projects/your-slurm-account/Serag/envs/drugbank-in-3d/bin/activate
pip install --no-index -r requirements.txt   # Alliance wheelhouse first
pip install -r requirements.txt               # fall back to PyPI for anything missing (e.g. rdkit, boltz)
```

**This has not been validated against Boltz-2 for this project.** Before
relying on it for a real run:

1. Confirm `boltz2` / the `boltz` Python package installs and runs a
   trivial `boltz predict` against `test.yaml`-style input under this venv.
2. Confirm GPU access works (`cuda/12.9` was what the validated run used;
   `python-build-bundle/2026a` may bundle a different CUDA version — check
   compatibility with the GPU driver on whatever partition
   `config.cluster_settings.GPU_SPEC` targets).
3. If either check fails, switch to Option A and update
   `config/cluster_settings.py` accordingly (`MODULES`, `VENV_PATH`).

## Installing boltz2_framework itself

Once the submodule is checked out (see the top-level README's
"Dependency on boltz2_framework" section):

```sh
pip install -e ./boltz2_framework
```

This makes `import boltz2_framework` work as an ordinary installed package
from anywhere the venv is active, matching how the framework's own README
documents its usage.

## RDKit note

`rdkit` is used directly by this project's own code
(`drugbank_pipeline/filtering.py`'s SMILES-parseability check), not just by
the framework's ligand-clustering tooling (which this project doesn't use).
Confirm it imports cleanly in whichever venv you settle on:

```sh
python -c "from rdkit import Chem; print(Chem.MolFromSmiles('CCO'))"
```
