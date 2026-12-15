# Environment setup

Boltz-2's own installation isn't documented anywhere upstream, so this doc
covers the full, working recipe for this cluster's module system, plus a
couple of non-obvious gotchas that aren't specific to this project but are
easy to lose time to.

## Setting up the venv

Two things matter for getting RDKit and Python set up correctly, both
already reflected in `ln3d_pipeline/config/cluster_settings.py`'s `MODULES` list:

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

`ln3d_pipeline/config/cluster_settings.py`'s `MODULES` and `VENV_PATH` already reflect
this exact recipe — this doc exists so the *why* behind that module list
isn't a mystery later.

### boltz's wheelhouse package is missing some of its own GPU dependencies

`cuequivariance_torch`, `cuequivariance_ops_torch_cu12`, and `triton` are
all needed by one of boltz's layers but aren't pulled in automatically by
`pip install boltz`. They're already pinned in `requirements.txt` with the
reasoning; install them the same way as everything else in that file.

### The Boltz-2 framework is vendored, not a submodule

The YAML generation and META-Farm layer lives in
`ln3d_pipeline/framework/`, vendored from the
`boltz2-parallel-framework` repository at tag v1.1.1. It used to be a git
submodule, which meant a clone needed `--recursive`, the real package sat
two directories deep at `boltz2_framework/boltz2_framework/`, and both
`ln3d_pipeline/__init__.py` and `bin/submit_pipeline.sh` carried
`sys.path`/`PYTHONPATH` workarounds to make imports resolve. All of that is
gone: it is now an ordinary subpackage, so running anything from the repo
root just works.

Its modules keep their command-line entry points, now under the new path:

```sh
python -m ln3d_pipeline.framework.precompute_msas /path/to/run_dir --workers 8
python -m ln3d_pipeline.framework.patch_msa_references /path/to/run_dir
python -m ln3d_pipeline.framework.farm_status boltz2_farm/
```

See `docs/framework.md` for the framework's own documentation.

## Configuring a deployment

Every value in `ln3d_pipeline/config/cluster_settings.py` that differs
between deployments is read from the environment, with the committed value
as the default. That is deliberate: the file in git stays a correct, public
template, and your own deployment never shows as a dirty working tree.

**Three of the defaults are placeholders and a run will fail or misbehave
until you set them**, which is the first thing to do on a new machine:

```sh
export LN3DP_SLURM_ACCOUNT=def-yourpi_gpu
export LN3DP_MAIL_USER=you@your-institution.ca
export LN3DP_VENV_PATH=$HOME/path/to/your/venv     # must actually exist
```

`ln3dp-doctor` reports what is set and what is missing, and
`python -m ln3d_pipeline.print_settings` prints the values any run would
actually use — worth checking before a long job rather than after.

### Deployment

| Variable | Default | Notes |
|---|---|---|
| `LN3DP_SLURM_ACCOUNT` | `your-slurm-account` | **Placeholder.** Charge a GPU job to a `_gpu` account |
| `LN3DP_MAIL_USER` | `you@example.com` | **Placeholder.** Where failure notifications go |
| `LN3DP_MAIL_TYPE` | `ALL` | Any `sbatch --mail-type` value; `NONE` to silence |
| `LN3DP_VENV_PATH` | `~/envs/drugbank-in-3d` | **Placeholder.** Sourced by every job script |

### Scheduler resources (Boltz-2 farm)

Sized for production runs of full-length targets. A small test should lower
them — asking for 250 GB to fold a handful of short sequences queues behind
work that genuinely needs it, for no benefit.

| Variable | Default |
|---|---|
| `LN3DP_GPU_SPEC` | `h100:1` |
| `LN3DP_CPUS_PER_TASK` | `14` |
| `LN3DP_MEM_PER_TASK` | `250G` |
| `LN3DP_RUNTIME_FARM_JOB` | `2:00:00` |

Note that Slurm reads `G` as 1024 MB, not 1000 MB, so `64G` is 65536 MB. It
says so in a `sbatch: NOTE:` line that is easy to skim past.

### Scale: where files go

Both default to off, and a run large enough to need one needs both. See
"Large runs" in the README, and `ln3dp-estimate` for the arithmetic on a
given dataset.

| Variable | Default | Effect |
|---|---|---|
| `LN3DP_OUTPUT_FORMAT` | `files` | `sqlite` or `zip` puts structures in one container instead of one file each |
| `LN3DP_MATERIALIZE_INPUTS` | unset | `1` makes each batch rebuild its YAMLs in `$SLURM_TMPDIR`, and packs the MSA cache too |

### Where alignments come from

Default is the ColabFold MSA server, which needs nothing installed — so
Ln3DP works on a laptop and on clusters with no local databases.

| Variable | Default | Effect |
|---|---|---|
| `LN3DP_MSA_PROVIDER` | `auto` | `colabfold`, `mmseqs2`, or `auto` |
| `LN3DP_MSA_DATABASES` | the CVMFS ColabFold DBs | ~578 GB of MMseqs2 databases |
| `LN3DP_MSA_MMSEQS2_VENV` | `~/envs/colabfold` | virtualenv holding `colabfold_search` |

`auto` uses the local MMseqs2 search only when **every** one of its
requirements is met, and the web service otherwise. Naming a provider
explicitly is a different promise: if `mmseqs2` is named and is not usable,
that is an error rather than a silent downgrade — someone asking for it is
trying to avoid hitting a free public service hundreds of thousands of
times, and quietly giving them the web service would do the thing they
asked to avoid.

Switch to `mmseqs2` at roughly ten thousand distinct sequences. Below that
the server is appropriate and the sequence-hash cache already deduplicates
heavily — the DrugBank run needed 2,790 alignments for 18,932 pairs.

Two things to know before selecting it:

- **It cannot run on a login node.** Searching a 578 GB index wants many
  cores and a lot of memory. ColabFold precompute runs on a login node
  because it needs internet and almost no CPU; the local search needs the
  opposite, so selecting it makes the MSA stage its own Slurm job
  (`slurm/stage_msa_precompute.sh`), with Stage B held behind it. That is
  automatic — `bin/submit_pipeline.sh` asks the provider where it must run
  and submits accordingly — but it is what the next table is for.
- **It cannot pair the chains of a complex.** A local search writes `.a3m`,
  which carries no taxonomy ids, and those are what drive multimer pairing
  (`parse_a3m` is called with `taxonomy=None`). Equivalent for a single
  chain, degraded for a protein–protein complex. `ln3dp-doctor` reports
  this as `pairs_chains`.

On an Alliance cluster the databases are already on CVMFS and need no
download. Elsewhere, fetch them from <https://colabfold.mmseqs.com/> and
point `LN3DP_MSA_DATABASES` at them.

#### The MSA job

Only read when the selected provider needs a compute node, which today means
`mmseqs2`. The ColabFold path ignores all of these.

| Variable | Default | Effect |
|---|---|---|
| `LN3DP_MSA_MODULES` | `mmseqs2` | Modules the MSA job loads on top of `MODULES` |
| `LN3DP_RUNTIME_STAGE_MSA` | `12:00:00` | Walltime for the MSA job |
| `LN3DP_MSA_JOB_CPUS` | `16` | Cores for `colabfold_search` |
| `LN3DP_MSA_JOB_MEM` | `128G` | Memory for it |
| `LN3DP_RUNTIME_STAGE_B` | `0:30:00` | Walltime for Stage B, on the occasions it is a job rather than a login-node step |

`mmseqs` is a binary on `PATH`, not a wheel, so `colabfold_search` cannot
find it without the module — set `LN3DP_MSA_MODULES=""` on a site with no
module system and put `mmseqs` on `PATH` yourself.

The three resource values are **starting points, not measurements**. The
right walltime depends entirely on how many distinct sequences a run has
(400,000 is a different job from 3,000), and memory mostly buys speed rather
than correctness, since `colabfold_search` is happiest with the index in page
cache. Watch the first real run and adjust; the Alliance user portal reports
what a job actually used.

The MSA job's exit code carries a distinction the rest of the chain depends
on: **1** means some sequences have no alignment, which is a normal partial
outcome — Stage B excludes exactly those cases and Stage D reports them per
pair as `FAILED_MSA_PRECOMPUTE` — while **2 or more** means the stage could
not run at all. Only the second fails the job, and that is why Stage B is
held behind it with `afterok` rather than `afterany`: a farm built against an
empty cache would fold every case with no alignment rather than fail.

### Optional backends

Only needed if you route cases to them; `ln3dp-doctor` reports which are
installed.

| Variable | Default |
|---|---|
| `LN3DP_HADDOCK3_VENV` | `~/envs/haddock3` |
| `LN3DP_HADDOCK3_CPUS` / `_MEM` / `_RUNTIME` | `16` / `32G` / `12:00:00` |
| `LN3DP_PROABC2_VENV` | `~/envs/proabc2` |
| `LN3DP_PROABC2_IMAGE` | `~/containers/proabc-2.sif` |
| `LN3DP_ALPHAFOLD2_VENV` | `~/envs/alphafold2` |
| `LN3DP_ALPHAFOLD2_PARAMS` | `~/alphafold2_params` |
| `LN3DP_ALPHAFOLD2_DATABASES` | `/cvmfs/bio.data.computecanada.ca/content/databases/Core/alphafold2_dbs/2024_01` |
| `LN3DP_ALPHAFOLD2_CPUS` / `_MEM` / `_RUNTIME` / `_GPU` | `8` / `64G` / `4:00:00` / `h100:1` |

### Database credentials

Never put a password in a connection string: on a shared machine it is
visible in `ps` and lands in shell history.

| Variable | Notes |
|---|---|
| `LN3DP_DB_PASSWORD` | Read directly |
| `LN3DP_DB_PASSWORD_FILE` | Path to a `0600` file holding it |

> **Not yet environment-driven**, and worth knowing before you go looking:
> `RUNS_ROOT`, `MAX_PROTEIN_LENGTH`, `QUOTA_GUARD_THRESHOLD_PCT`,
> `MEM_PER_TASK_OOM_RETRY`, the non-farm stage runtimes, and the conformer
> settings. These still require editing the file. A config-file layer that
> subsumes all of it in one pass is planned rather than adding variables one
> at a time, which is how a settings module ends up half environment-driven
> with no way to tell which half.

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
