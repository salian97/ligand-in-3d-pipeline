"""
Single settings module for this pipeline's cluster-specific values.

Every sbatch template, driver script, and CLI entry point imports from here
instead of embedding an account name, path, or resource request as a
literal constant scattered across multiple scripts.

This file holds *what* the settings are and why each default is what it is.
Where a value comes from is one rule, and it lives next door in
`sources.py`:

    command-line flag  >  environment  >  config file  >  committed default

So there are three ways to point a new deployment somewhere else, and
editing this file is the last of them:

    ln3dp init                                  # writes the config file
    ~/.config/ln3dp/config.toml                 # or edit it yourself
    export LN3DP_SLURM_ACCOUNT=def-yourpi       # for one shell or one job

Every setting below is overridable by all three. The environment variable
is `LN3DP_` plus the setting's own name, except for the handful marked with
`env=`, which were published as shorter names before this module existed
and must keep working. `docs/environment.md` is the table; `ln3dp-doctor`
prints each value with where it came from.

The checked-in defaults stay honest placeholders, so a fresh clone is a
correct template rather than a copy of one site's account name -- and so
that configuring a deployment never shows up as a modified tracked file in
every `git status` for the rest of the session.

Import this module, not the names inside it:

    from ln3d_pipeline.config import cluster_settings
    ledger = RunLedger(cluster_settings.RUN_LEDGER_PATH)   # read when used

`from ln3d_pipeline.config.cluster_settings import RUN_LEDGER_PATH` copies the
value into
the importing module at import time, so anything that later overrides it --
a test redirecting state to a temporary directory, or a future caller
reconfiguring between runs -- is silently ignored by whichever module
imported first. The sbatch-template settings in orchestrate.py and
prepare_farm.py are the exception: they are deployment values read once to
build a job script, and nothing overrides them in process.
"""

from pathlib import Path

from ln3d_pipeline.config.sources import setting, verify_keys

# --- SLURM ---
# The three site-specific values. Marked as placeholders because no run can
# succeed on the committed ones: `ln3dp-doctor` says so rather than leaving
# a stranger's first run to find out from sbatch.
SLURM_ACCOUNT = setting(
    "SLURM_ACCOUNT", "your-slurm-account", placeholder=True,
    description="Account a job is charged to; charge a GPU job to a _gpu account")
MAIL_USER = setting(
    "MAIL_USER", "you@example.com", placeholder=True,
    description="Where job failure notifications go")
MAIL_TYPE = setting(
    "MAIL_TYPE", "ALL",
    description="Any sbatch --mail-type value; NONE to silence")

# --- Execution (ln3d_pipeline.executors) ---
# How a farm's cases are fanned out -- independent of which tool runs each
# one. "auto" takes the most capable option this machine has, in the order
# executors.AUTO_ORDER states. A run records what it resolved, so its retry
# rounds use the same executor whatever this says by then.
EXECUTOR = setting(
    "EXECUTOR", "auto",
    description='How farm cases are run: "auto", "metafarm", "slurm", "local" or "parallel"')

# How many jobs one farm may queue. Slurm counts every array task as a job,
# and Alliance clusters allow 1,000 queued per account; 998 leaves room for
# the Stage C job that queues behind the farm. Both Slurm executors respect
# it -- META-Farm as its NJOBS_MAX, the plain array by running several
# batches per task once a farm has more batches than this.
MAX_FARM_JOBS = setting(
    "MAX_FARM_JOBS", 998,
    description="Most array tasks one farm queues; Slurm counts each as a job")

# At most this many of a farm's array tasks run at once (sbatch's
# --array=1-N%C); 0 means no limit. Plain Slurm executor only -- META-Farm
# builds the --array argument itself. Worth setting to share a group
# allocation politely, and because a run's peak file count grows with how
# many batches are in flight at once, not with how many there are.
ARRAY_CONCURRENCY = setting(
    "ARRAY_CONCURRENCY", 0,
    description="Array tasks of one farm running at once; 0 for no limit (slurm executor)")

# The pool on this machine, for the local and parallel executors
# (ln3d_pipeline.executors.local, .parallel). 0 workers means
# size it: one per visible GPU for a GPU backend, cores / cpus_per_task for
# a CPU one. LOCAL_GPUS names the cards to pin workers to -- "auto" asks
# CUDA_VISIBLE_DEVICES and then nvidia-smi, "none" means there are none.
LOCAL_WORKERS = setting(
    "LOCAL_WORKERS", 0,
    description="local/parallel executors: cases at once; 0 sizes it to GPUs or cores")
LOCAL_GPUS = setting(
    "LOCAL_GPUS", "auto",
    description='local/parallel executors: GPUs to pin workers to, e.g. "0,1"; "auto" or "none"')

# The committed values are sized for a production run of full-length
# targets. A small test asking for 14 cores and 250 GB queues behind work
# that needs them, for no benefit -- and the Alliance asks that a job
# request only what it actually uses.
GPU_SPEC = setting("GPU_SPEC", "h100:1", description="sbatch --gpus-per-node value")
CPUS_PER_TASK = setting("CPUS_PER_TASK", 14, description="Cores per farm task")
MEM_PER_TASK = setting("MEM_PER_TASK", "250G", description="Memory per farm task")
# Bumped memory profile used for a single OOM-triggered retry round (Stage C).
# Starting point pending real OOM data from this pipeline's own runs.
MEM_PER_TASK_OOM_RETRY = setting(
    "MEM_PER_TASK_OOM_RETRY", "375G",
    description="Memory for the one OOM-triggered retry round")

RUNTIME_STAGE_A = setting("RUNTIME_STAGE_A", "0:30:00")   # filtering + YAML generation (CPU-only)
RUNTIME_FARM_JOB = setting("RUNTIME_FARM_JOB", "2:00:00")  # per farm job: a metajob or an array task
RUNTIME_STAGE_C = setting("RUNTIME_STAGE_C", "0:10:00")   # orchestrator: status check + next-round submission, no GPU work itself
RUNTIME_STAGE_D = setting("RUNTIME_STAGE_D", "1:00:00")   # consolidation + QA report
RUNTIME_STAGE_E = setting("RUNTIME_STAGE_E", "0:30:00")   # upload stage

# Environment modules, confirmed compatible with the Alliance wheelhouse's
# boltz==2.2.1 build and with rdkit/2024.09.6 -- see docs/environment.md.
#
# rdkit MUST be loaded here, before the venv is created/activated: the
# wheelhouse's "rdkit" wheel is a deliberate dummy that refuses to install
# and tells you to load the module instead (see docs/environment.md). An
# explicit python/3.11.5 is also required in the load line itself (not
# just pulled in transitively by rdkit) -- the cluster's virtualenv wrapper
# refused to create a venv without it explicitly present.
#
# A site with no module system sets this to the empty string.
MODULES = setting(
    "MODULES",
    ["python/3.11.5", "gcc", "rdkit/2024.09.6", "python-build-bundle/2026a", "meta-farm"],
    description="Environment modules every job loads, space-separated")

VENV_PATH = setting(
    "VENV_PATH", "~/envs/drugbank-in-3d", placeholder=True,
    description="Virtualenv sourced by every job script; must actually exist")

# --- Paths ---
# This file sits at ln3d_pipeline/config/cluster_settings.py, so the repo
# root is three levels up. Derived rather than configurable: it is where
# this code *is*, not a choice, and the sbatch script paths in
# orchestrate.py hang off it, so the depth has to track this file's
# location exactly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Ephemeral per-run YAML/farm/output trees live on scratch, not the project
# filesystem -- they're large, regenerable from the input CSV plus this
# pipeline's code, and scratch is the right tier for active, non-backed-up
# working data.
RUNS_ROOT = setting(
    "RUNS_ROOT", Path("~/scratch/drugbank-in-3d-runs").expanduser(),
    description="Where per-run working directories go; wants scratch, not project")

# The cross-run registries. Configurable because the default puts them
# inside the clone, which is wrong for a deployment that runs from a
# read-only checkout or shares one ledger between several. The two files
# below stay derived from it, so moving the directory moves both.
STATE_DIR = setting(
    "STATE_DIR", PROJECT_ROOT / "state",
    description="Where the run ledger and upload registry live")
RUN_LEDGER_PATH = STATE_DIR / "run_ledger.csv"
UPLOAD_REGISTRY_PATH = STATE_DIR / "uploaded_registry.csv"

# --- Filtering (ln3d_pipeline.filtering) ---
# Conservative starting point pending real GPU-memory data from this
# pipeline's own runs; tune per your GPU budget.
MAX_PROTEIN_LENGTH = setting(
    "MAX_PROTEIN_LENGTH", 1000,
    description="Targets longer than this are filtered out before folding")

# --- META-Farm / quota guard (ln3d_pipeline.framework.meta_farm_integration) ---
QUOTA_GUARD_THRESHOLD_PCT = setting(
    "QUOTA_GUARD_THRESHOLD_PCT", 97,
    description="Refuse to submit when the filesystem is this full, by files or space")

# --- Output aggregation (ln3d_pipeline.aggregate) ---
# Where predicted structures go: "sqlite", "zip" or "files". The default is
# "files" -- today's behaviour, one structure per file -- because changing
# where a run's results live is not something a version bump should do to
# somebody silently.
#
# Set it to "sqlite" for anything large. The quota that stops a big run is
# the file count, not the space: /scratch here allows a million files, and
# `ln3dp-estimate` puts a 400,000-case run at roughly 1.6 million. "sqlite"
# rather than "zip" because a farm job can be killed by walltime mid-write,
# and SQLite's commit is atomic where an interrupted zip can lose its whole
# central directory.
OUTPUT_FORMAT = setting(
    "OUTPUT_FORMAT", "files",
    description='Where structures go: "files", "sqlite" or "zip"')

# Whether each batch rebuilds its own YAML inputs at run time, into
# $SLURM_TMPDIR, instead of Stage A writing every case's YAML up front.
# The other half of the same file-count problem: at 400,000 cases that is
# 400,000 files sitting on /scratch for the life of the run, almost all of
# them waiting their turn. Node-local storage is not on the shared
# filesystem, so a rebuilt batch never counts against its quota at all.
#
# Kept separate from OUTPUT_FORMAT because they are genuinely separate --
# one is about where results go, the other about where inputs come from --
# but a run large enough to need one needs both. `ln3dp-estimate` reports
# the arithmetic for a given dataset.
MATERIALIZE_INPUTS = setting(
    "MATERIALIZE_INPUTS", False,
    description="Rebuild each batch's YAMLs in $SLURM_TMPDIR instead of on scratch")

# --- Orchestration (ln3d_pipeline.orchestrate) ---
DEFAULT_MAX_ROUNDS = setting(
    "DEFAULT_MAX_ROUNDS", 4, description="Retry rounds before a run gives up")

# --- MSA precompute (ln3d_pipeline.framework.precompute_msas) ---
MSA_SERVER_URL = setting("MSA_SERVER_URL", "https://api.colabfold.com")
MSA_PRECOMPUTE_WORKERS = setting(
    "MSA_PRECOMPUTE_WORKERS", 8,
    description="Concurrent requests to the ColabFold server")

# Where alignments come from: "colabfold", "mmseqs2", or "auto".
#
# "auto" uses the local MMseqs2 search when every one of its requirements is
# met and the ColabFold server otherwise -- never a half-configured local
# search, because that failure would arrive hours into a run as thousands of
# sequences with no alignment. Naming a provider explicitly is a different
# promise: if it is not usable, that is an error rather than a fallback.
#
# The default stays the web service because it needs nothing installed, so
# Ln3DP works on a laptop and on clusters with no local databases. Switch at
# roughly ten thousand distinct sequences, where one request per case starts
# being abusive to a free shared service.
MSA_PROVIDER = setting(
    "MSA_PROVIDER", "auto", description='"colabfold", "mmseqs2" or "auto"')

# ColabFold's MMseqs2 databases (~578 GB). On Alliance clusters these are
# already on CVMFS and need no download; elsewhere, fetch them from
# https://colabfold.mmseqs.com/ and point this at them.
MSA_DATABASES = setting(
    "MSA_DATABASES",
    "/cvmfs/bio.data.computecanada.ca/content/databases/Core/colabfold_dbs/2026_03_25",
    description="~578 GB of MMseqs2 databases, for the local search")

# Virtualenv holding colabfold_search. Its own, not the project's: colabfold
# pins jax, which cannot share an interpreter with Boltz-2's torch.
MSA_MMSEQS2_VENV = setting("MSA_MMSEQS2_VENV", "~/envs/colabfold")

# --- The MSA stage as a Slurm job (slurm/stage_msa_precompute.sh) ---
# Only used when the selected provider says it needs a compute node, which
# today means the local MMseqs2 search. The ColabFold path still runs
# inline on the login node and ignores everything below.
#
# Modules the MSA job loads on top of MODULES. `mmseqs` is a binary on
# PATH, not a wheel, so colabfold_search cannot find it without this. Set
# LN3DP_MSA_MODULES="" on a site with no module system and put mmseqs on
# PATH yourself.
MSA_MODULES = setting(
    "MSA_MODULES", ["mmseqs2"],
    description="Modules the MSA job loads on top of MODULES")

# Starting points, not measured values. colabfold_search is happiest with
# the index in page cache, so memory mostly buys speed rather than
# correctness, and the right walltime depends entirely on how many distinct
# sequences a run has -- 400,000 is a different job from 3,000.
RUNTIME_STAGE_MSA = setting("RUNTIME_STAGE_MSA", "12:00:00")
MSA_JOB_CPUS = setting(
    "MSA_JOB_CPUS", 16, description="Cores for colabfold_search")
MSA_JOB_MEM = setting("MSA_JOB_MEM", "128G")

# Stage B, on the rare occasion it is a job rather than a login-node step:
# it writes farm directories and calls submit.run, so it is short and
# CPU-light, but it is not instantaneous for a few hundred thousand cases.
RUNTIME_STAGE_B = setting("RUNTIME_STAGE_B", "0:30:00")

# --- Conformer generation (ln3d_pipeline.conformers) ---
# Free-ligand 3D ensembles, written beside the predicted complexes in
# <run_dir>/consolidated/sdf/. Ten conformers is what the paper reports, and
# the fixed seed keeps a rerun reproducible.
#
# This runs inside Stage A and is bounded by that job's CPU allocation.
# Budget roughly 0.4 CPU-seconds per *unique* small-molecule ligand -- the
# historical DrugBank run has 2,171 unique ligands behind its 18,932 pairs,
# so about 14 CPU-minutes. If a future input is much larger, raise
# RUNTIME_STAGE_A and the --cpus-per-task in slurm/stage_a_generate_yamls.sh
# together, or set this to False and run the stage separately.
GENERATE_CONFORMERS = setting(
    "GENERATE_CONFORMERS", True,
    description="Generate free-ligand conformer ensembles during Stage A")
N_CONFORMERS = setting("N_CONFORMERS", 10)
CONFORMER_SEED = setting("CONFORMER_SEED", 42)

# --- Antibody-antigen docking (ln3d_pipeline.connectors.antibody) ---
# Two tools that cannot share this project's environment, for different
# reasons, so each is reached through its own -- see the ExecutionEnvironment
# docstring in ln3d_pipeline/connectors/base.py.
#
# HADDOCK3 needs numpy >= 2 while Boltz-2 here runs on 1.26, so it gets its
# own virtualenv:
#
#     module load python/3.11.5
#     virtualenv ~/envs/haddock3 && source ~/envs/haddock3/bin/activate
#     pip install haddock3            # ships a pre-built CNS for linux-x86_64
#
# Put it somewhere with inode headroom: a venv is 10-20k files, and a
# project allocation can sit close to its file quota. `diskusage_report`
# shows both space and file counts.
HADDOCK3_VENV = setting("HADDOCK3_VENV", "~/envs/haddock3")

# ProABC-2 is optional: it predicts the antibody paratope that becomes
# HADDOCK3's restraints, and only for *conventional* antibodies, since it
# needs both a heavy and a light chain.
#
# v1.0.1 (verified 2026-12-08) runs on Python 3.10-3.13 with no TensorFlow,
# so it gets an ordinary virtualenv. It needs its own only because it caps at
# pandas<3 while this project runs pandas 3. Install from git -- PyPI still
# serves 0.1.2, which is the old TensorFlow 1.14 / Python 3.7 release:
#
#     module load python/3.11.5 hmmer
#     virtualenv ~/envs/proabc2
#     ~/envs/proabc2/bin/pip install \
#         'proabc-2 @ git+https://github.com/haddocking/proABC-2@v1.0.1'
#
# It also needs IgBLAST, which has no Lmod module on this cluster. Stage the
# NCBI tarball from a LOGIN node; compute nodes have no internet.
PROABC2_VENV = setting("PROABC2_VENV", "~/envs/proabc2")

# The v0.1.2 container, kept only so a deployment that already pulled it is
# not broken. Superseded by PROABC2_VENV above.
PROABC2_IMAGE = setting("PROABC2_IMAGE", "~/containers/proabc-2.sif")

# HADDOCK3's farm jobs. CPU-only by design -- see Haddock3Predictor.resources()
# -- so no GPU_SPEC equivalent exists here. Starting points pending real timing
# data from this pipeline's own antibody runs; HADDOCK3 parallelises across
# cores, so CPUS_PER_TASK is the dial that matters.
#
# The three `env=` names here are shorter than their settings. They were
# published in docs/environment.md before this module existed and are in
# deployments' job scripts, so they keep working as written.
HADDOCK3_CPUS_PER_TASK = setting(
    "HADDOCK3_CPUS_PER_TASK", 16, env="LN3DP_HADDOCK3_CPUS")
HADDOCK3_MEM_PER_TASK = setting(
    "HADDOCK3_MEM_PER_TASK", "32G", env="LN3DP_HADDOCK3_MEM")
HADDOCK3_RUNTIME = setting("HADDOCK3_RUNTIME", "12:00:00")

# -- AlphaFold2 (paper section 2.4) ------------------------------------------
#
# A separate virtualenv, for the GPU stack rather than for numpy: jaxlib ships
# its own CUDA 12 runtime and cannot share an interpreter with Boltz-2's torch.
#
# **Two installs, both required.** Verified 2026-12-08 on Nibi; neither is
# obvious and skipping either leaves a venv that looks fine and is not:
#
#   1. `pip install --no-index alphafold==2.3.2` cannot succeed here at all.
#      The wheel is in the wheelhouse but none of its pinned dependencies are
#      installable on Python 3.11 -- dm-tree 0.1.6 ships only cp37/cp310
#      builds, and tensorflow 2.11.0 and scipy 1.7.0 are absent entirely.
#      alphafold_colabfold 2.3.4 is the same model and the same weights with
#      ColabFold's data pipeline, and is the variant built for precomputed
#      MSAs, which is this pipeline's default mode.
#
#   2. Its default dependency resolution is broken in a way that only shows
#      on complexes. Plainly installed it pulls numpy 2.4.2 and jax 0.10.2,
#      and in that combination AlphaFold2's monomer path works while every
#      multimer raises inside msa_pairing.py -- numpy 2.0 removed `np.string_`
#      and stopped accepting `np.sum(generator)`. jax 0.10 in turn requires
#      numpy >= 2, so the fix is a matched older stack.
#
#     module load python/3.11.5
#     virtualenv --no-download ~/envs/alphafold2
#     ~/envs/alphafold2/bin/pip install --no-index alphafold_colabfold==2.3.4
#     ~/envs/alphafold2/bin/pip install --no-index 'numpy<2' jax==0.4.28 \
#         jaxlib==0.4.28+cuda12.cudnn89.computecanada dm_haiku==0.0.11
#
# About 2.7 GB and ~12 minutes, most of it TensorFlow and jaxlib. Put it on a
# filesystem with inode headroom: a venv is tens of thousands of small files.
ALPHAFOLD2_VENV = setting("ALPHAFOLD2_VENV", "~/envs/alphafold2")

# Model parameters -- about 3.8 GB, downloaded once on a LOGIN node. These are
# CC BY 4.0, unlike AlphaFold3's, which are gated and non-redistributable.
ALPHAFOLD2_PARAMS = setting("ALPHAFOLD2_PARAMS", "~/alphafold2_params")

# Only needed for MSA_MODE_NATIVE. The reuse mode feeds AlphaFold2 the MSAs
# this pipeline already computes, and then no database is read at all.
ALPHAFOLD2_DATABASES = setting(
    "ALPHAFOLD2_DATABASES",
    "/cvmfs/bio.data.computecanada.ca/content/databases/Core/alphafold2_dbs/2024_01")

# AlphaFold2's farm jobs. Less host memory than Boltz-2 (which holds a
# diffusion model and an affinity module); the GPU is the binding constraint.
ALPHAFOLD2_CPUS_PER_TASK = setting(
    "ALPHAFOLD2_CPUS_PER_TASK", 8, env="LN3DP_ALPHAFOLD2_CPUS")
ALPHAFOLD2_MEM_PER_TASK = setting(
    "ALPHAFOLD2_MEM_PER_TASK", "64G", env="LN3DP_ALPHAFOLD2_MEM")
ALPHAFOLD2_RUNTIME = setting("ALPHAFOLD2_RUNTIME", "4:00:00")
ALPHAFOLD2_GPU_SPEC = setting(
    "ALPHAFOLD2_GPU_SPEC", "h100:1", env="LN3DP_ALPHAFOLD2_GPU")


# Last, when every setting above has been declared and the registry is
# therefore complete. A key in the config file that is not one of them had
# no effect, and a key that had no effect is indistinguishable from a
# setting that did not work.
verify_keys()
