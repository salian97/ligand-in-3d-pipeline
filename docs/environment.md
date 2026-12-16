# Environment setup

Boltz-2's own installation isn't documented anywhere upstream, so this doc
covers the full, working recipe for this cluster's module system, plus a
couple of non-obvious gotchas that aren't specific to this project but are
easy to lose time to.

**Ln3DP needs Python 3.11 or newer.** Settings are read with `tomllib`,
which is in the standard library from 3.11. This bites in one place that is
easy to miss: the stage scripts read their settings *before* their
`module load` line, deliberately, since nothing before it needs the
virtualenv — so that runs under whatever `python3` the site provides. On
an Alliance cluster that is already 3.11; elsewhere, check.

`ln3dp-init` does everything in the next two sections for you, and asks
first. The recipe is here because it is worth being able to read, and
because `ln3dp-init` runs exactly these commands.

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

Run `ln3dp-init`. It looks at the machine, asks four questions, writes
`~/.config/ln3dp/config.toml`, and finishes by running `ln3dp-doctor` so the
first thing you see is what works and what does not. It will also offer to
build the virtualenv and install the optional extras; nothing is installed
without being shown in full and agreed to.

Everything below is what it writes, and how to do it by hand.

### Where a value comes from

Highest wins:

| | |
|---|---|
| a command-line flag | the most deliberate thing you can do |
| an environment variable | `LN3DP_CPUS_PER_TASK=2 …` — one job, one shell |
| `$LN3DP_CONFIG` | a named file, which **replaces** the two below |
| `.ln3dp.toml` beside the clone | settings belonging to this checkout |
| `~/.config/ln3dp/config.toml` | yours; what `ln3dp-init` writes |
| the committed default | `ln3d_pipeline/config/cluster_settings.py` |

The two ambient files merge key by key, so a project file can override one
value without restating the rest. **`$LN3DP_CONFIG` does not merge**: it
replaces both, so a file a job or a test points at means the same thing on
any machine, whatever the person running it keeps in their home directory.
The cost is that a key it leaves out falls back to the committed default
rather than to your own value, which is why a `$LN3DP_CONFIG` naming a file
that does not exist is an error rather than a quiet fallback.

`ln3dp-doctor` prints every setting with where its value came from, and
says loudly which ones are still committed defaults.

### Keys and variable names

A config key is the lower-case of the setting's name; the environment
variable is `LN3DP_` plus that name. So `CPUS_PER_TASK` is
`cpus_per_task = 14` in a file and `LN3DP_CPUS_PER_TASK=14` in a shell.
Keys are flat — no TOML tables — and an unknown key is an error naming the
file and the nearest real key, because a key with no effect is
indistinguishable from a setting that did not work.

Five variables were published before this rule existed and keep their
shorter names: `LN3DP_HADDOCK3_CPUS`, `LN3DP_HADDOCK3_MEM`,
`LN3DP_ALPHAFOLD2_CPUS`, `LN3DP_ALPHAFOLD2_MEM` and `LN3DP_ALPHAFOLD2_GPU`.
Their config keys follow the ordinary rule
(`haddock3_cpus_per_task`, and so on).

**Never put a secret in a config file.** The database password is read from
the environment and is refused as a config key by name.

### Doing it by hand

**Three of the committed defaults are placeholders and a run will fail or
misbehave until you set them**, which is the first thing to do on a new
machine:

```toml
# ~/.config/ln3dp/config.toml
slurm_account = "def-yourpi_gpu"
mail_user     = "you@your-institution.ca"
venv_path     = "/home/you/envs/ln3dp"     # must actually exist
```

or, for one shell:

```sh
export LN3DP_SLURM_ACCOUNT=def-yourpi_gpu
export LN3DP_MAIL_USER=you@your-institution.ca
export LN3DP_VENV_PATH=$HOME/path/to/your/venv     # must actually exist
```

`ln3dp-doctor` reports what is set and what is missing, and
`python -m ln3d_pipeline.print_settings` prints the values any run would
actually use — worth checking before a long job rather than after.

### What a run records

Stage A writes `<run_dir>/settings.toml`: every setting with the value that
run used, and a comment on each saying where it came from. It is not a log —
it is a config file, so

```sh
export LN3DP_CONFIG=<run_dir>/settings.toml
```

reproduces that run's configuration anywhere. Every stage after Stage A
pins itself to it, so editing your own config while a run is queued no
longer changes the run in flight. An `LN3DP_*` variable still overrides the
pin, which is how a stage resubmitted by hand asks for more memory.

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

### How cases are run

Which tool runs a case and how cases are fanned out are separate choices.
The first follows from the input (see `ln3dp-check`); this is the second.
`ln3dp-doctor` shows what `auto` picks here and why.

| Variable | Default | Effect |
|---|---|---|
| `LN3DP_EXECUTOR` | `auto` | `metafarm` (META-Farm's `submit.run`, Alliance clusters), `slurm` (a plain `sbatch --array`, any Slurm cluster), `local` (a pool of workers on this machine, no scheduler) or `parallel` (the same pool run by GNU Parallel, or `xargs -P`; Linux). `auto` picks the first of the first three that works here, in that order; `parallel` only when named |
| `LN3DP_MAX_FARM_JOBS` | `998` | Most array tasks one farm queues. Slurm counts each as a job; Alliance allows 1,000 per account. Above it, each task runs several batches in turn |
| `LN3DP_ARRAY_CONCURRENCY` | `0` | `slurm` only: at most this many of a farm's tasks at once (`--array=1-N%C`). `0` is no limit. Peak file count grows with this, not with run size |
| `LN3DP_LOCAL_WORKERS` | `0` | `local` and `parallel`: cases at once. `0` is one per visible GPU, or cores ÷ `cpus_per_task` for a CPU backend |
| `LN3DP_LOCAL_GPUS` | `auto` | `local` and `parallel`: GPUs to pin workers to, e.g. `0,1`. `auto` reads `CUDA_VISIBLE_DEVICES`, then `nvidia-smi -L`; `none` means there are none |

With `local` or `parallel`, `bin/submit_pipeline.sh` runs every stage itself and stays in
the foreground until the QA report is written — start it under `nohup` or
`tmux` for anything long. A GPU backend on a machine with no visible GPU is
refused before anything runs. Boltz-2 needs CUDA, so on a Mac `local` is for
preparing inputs, not folding them.

A run records the executor it resolved in `orchestration_state.json`, and its
retry rounds read it from there, so changing this mid-run affects only the
next run.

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
| `LN3DP_HADDOCK3_CPUS` | `16` |
| `LN3DP_HADDOCK3_MEM` | `32G` |
| `LN3DP_HADDOCK3_RUNTIME` | `12:00:00` |
| `LN3DP_PROABC2_VENV` | `~/envs/proabc2` |
| `LN3DP_PROABC2_IMAGE` | `~/containers/proabc-2.sif` |
| `LN3DP_ALPHAFOLD2_VENV` | `~/envs/alphafold2` |
| `LN3DP_ALPHAFOLD2_PARAMS` | `~/alphafold2_params` |
| `LN3DP_ALPHAFOLD2_DATABASES` | `/cvmfs/bio.data.computecanada.ca/content/databases/Core/alphafold2_dbs/2024_01` |
| `LN3DP_ALPHAFOLD2_CPUS` | `8` |
| `LN3DP_ALPHAFOLD2_MEM` | `64G` |
| `LN3DP_ALPHAFOLD2_RUNTIME` | `4:00:00` |
| `LN3DP_ALPHAFOLD2_GPU` | `h100:1` |

### Database credentials

Never put a password in a connection string: on a shared machine it is
visible in `ps` and lands in shell history.

| Variable | Notes |
|---|---|
| `LN3DP_DB_PASSWORD` | Read directly |
| `LN3DP_DB_PASSWORD_FILE` | Path to a `0600` file holding it |

### Everything else

These used to require editing a tracked file. They do not any more: every
setting resolves through the same layer, so the answer to "can I change
this without editing the repository" is yes for all of them.

| Variable | Default | Notes |
|---|---|---|
| `LN3DP_RUNS_ROOT` | `~/scratch/drugbank-in-3d-runs` | Where per-run directories go; wants scratch, not project |
| `LN3DP_STATE_DIR` | `<repo>/state` | The run ledger and upload registry. Move it to run from a read-only checkout, or to share one ledger between several |
| `LN3DP_MODULES` | the cluster list | Space-separated. Empty on a site with no module system |
| `LN3DP_MAX_PROTEIN_LENGTH` | `1000` | Longer targets are filtered out before folding |
| `LN3DP_QUOTA_GUARD_THRESHOLD_PCT` | `97` | Defer cases rather than risk a batch crashing mid-write |
| `LN3DP_MEM_PER_TASK_OOM_RETRY` | `375G` | The one OOM-triggered retry round |
| `LN3DP_RUNTIME_STAGE_A` | `0:30:00` | Filtering and YAML generation |
| `LN3DP_RUNTIME_STAGE_C` | `0:10:00` | The retry orchestrator |
| `LN3DP_RUNTIME_STAGE_D` | `1:00:00` | Consolidation and the QA report |
| `LN3DP_RUNTIME_STAGE_E` | `0:30:00` | The upload stage |
| `LN3DP_DEFAULT_MAX_ROUNDS` | `4` | Retry rounds before a run gives up |
| `LN3DP_MSA_SERVER_URL` | `https://api.colabfold.com` | |
| `LN3DP_MSA_PRECOMPUTE_WORKERS` | `8` | Concurrent requests to that server |
| `LN3DP_GENERATE_CONFORMERS` | `true` | Free-ligand ensembles during Stage A |
| `LN3DP_N_CONFORMERS` | `10` | What the paper reports |
| `LN3DP_CONFORMER_SEED` | `42` | Keeps a rerun reproducible |

`RUN_LEDGER_PATH` and `UPLOAD_REGISTRY_PATH` are not settings: they follow
`STATE_DIR`, so moving the directory moves both. `PROJECT_ROOT` is not one
either — it is where the code is, not a choice.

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
