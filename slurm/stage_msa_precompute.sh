#!/bin/bash
#SBATCH -A your-slurm-account
#SBATCH -t 12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=FAIL
#
# The MSA stage, as a job. Only used when the selected provider says it
# needs a compute node -- today that means the local MMseqs2 search.
#
# The ColabFold server does NOT come through here. It needs internet and
# almost no CPU, compute nodes have no internet, and so it runs inline on
# the login node exactly as it always has (bin/submit_pipeline.sh). A
# search against ~578 GB of databases is the opposite case on every axis:
# no network, many cores, a lot of memory, and hours of it. That is
# precisely the work the Alliance asks people to keep off a login node.
#
# CPU-only: colabfold_search does not use a GPU, and MMseqs2-GPU is not
# what this runs.
#
# The #SBATCH directives above are only fallback defaults for running this
# script directly -- bin/submit_pipeline.sh passes the real values from
# ln3d_pipeline/config/cluster_settings.py as explicit sbatch CLI
# overrides instead.
#
# Usage: sbatch stage_msa_precompute.sh <RUN_DIR> <MSA_FORMAT>
set -euo pipefail

RUN_DIR="$1"
MSA_FORMAT="${2:-files}"

# NOT ${BASH_SOURCE[0]}-based: Slurm executes a COPY of this script from a
# spool dir, so that would resolve to the wrong place. SLURM_SUBMIT_DIR is
# set by Slurm to wherever sbatch was invoked from (always the repo root).
cd "$SLURM_SUBMIT_DIR"

# Pin this stage to the configuration the run started with, before
# anything reads a setting. See slurm/pin_run_settings.sh.
source slurm/pin_run_settings.sh "$@"

# Captured first, then evaluated: `eval "$(cmd)"` discards cmd's exit
# status, so a config file this cannot read would reach `module load
# $MODULES` with nothing set and fail there instead, naming a variable
# rather than the file. Python has already said what is wrong on stderr.
SETTINGS="$(python3 -m ln3d_pipeline.print_settings)" || exit 1
eval "$SETTINGS"
# Empty on a site with no module system, where MODULES is set to "" and
# the environment is whatever the caller already has. Unguarded, `module
# load` with no arguments fails and takes the whole script with it.
if [[ -n "${MODULES:-}" ]]; then
  module load $MODULES
fi
# mmseqs is a binary on PATH rather than a wheel, so colabfold_search
# cannot find it without this. Empty on a site with no module system.
if [[ -n "${MSA_MODULES:-}" ]]; then
  module load $MSA_MODULES
fi
source "$VENV_PATH/bin/activate"

# The exit code carries a distinction Stage B's dependency depends on, so
# it is not swallowed the way the login-node call swallows it:
#
#   0  every sequence aligned
#   1  some sequences failed -- a normal, partial outcome. Stage B excludes
#      exactly those cases (msa_excluded_subdirs.csv) and Stage D reports
#      them per pair as FAILED_MSA_PRECOMPUTE. The run should continue.
#   2+ the stage could not run at all (no usable provider). Nothing
#      downstream can do anything useful, so this job fails and the
#      afterok dependency keeps Stage B from starting on an empty cache.
set +e
python -m ln3d_pipeline.framework.precompute_msas "$RUN_DIR" \
  --workers "$MSA_PRECOMPUTE_WORKERS" \
  --msa-server-url "$MSA_SERVER_URL" \
  --msa-format "$MSA_FORMAT"
PRECOMPUTE_RC=$?
set -e

if [[ "$PRECOMPUTE_RC" -ge 2 ]]; then
  echo "[stage_msa] MSA precompute could not run (exit $PRECOMPUTE_RC). Run ln3dp-doctor." >&2
  exit "$PRECOMPUTE_RC"
fi
if [[ "$PRECOMPUTE_RC" -eq 1 ]]; then
  echo "[stage_msa] some sequences have no alignment; Stage B will exclude them (see $RUN_DIR/msa_precompute_failures.log)." >&2
fi

# Patching rewrites each YAML to point at the MSA just computed for it.
# With --materialize-inputs there are no YAMLs to rewrite: a batch builds
# its own at run time, by which point this cache exists, so the real path
# is written the first time. Same reasoning as bin/submit_pipeline.sh,
# which owns this step when precompute runs on the login node.
if [[ "${LN3DP_MATERIALIZE_INPUTS:-0}" == "1" ]]; then
  echo "[stage_msa] skipping MSA patch: inputs are built per batch, with MSAs resolved at that point." >&2
else
  python -m ln3d_pipeline.framework.patch_msa_references "$RUN_DIR"
fi
