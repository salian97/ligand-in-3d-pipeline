#!/bin/bash
#SBATCH -A your-slurm-account
#SBATCH -t 0:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=FAIL
#
# Stage B, as a job. Used only when the MSA stage became a job too (a local
# MMseqs2 search), because Stage B has to run *after* it: it reads the
# precompute failure log to decide which cases to exclude, so running it
# early would submit cases that have no alignment at all.
#
# Ordinarily Stage B is a login-node step inside bin/submit_pipeline.sh,
# which then chains Stage C itself. Here there is no login-node script left
# to do that -- this job is the last thing holding the run together -- so
# --chain-stage-c makes Stage B submit Stage C behind its own farm jobs.
#
# Submitting jobs from inside a job is fine and already how the rest of the
# chain works: Stage C builds and submits every retry round from a compute
# node, and this needs the same meta-farm module for submit.run.
#
# The #SBATCH directives above are only fallback defaults for running this
# script directly -- bin/submit_pipeline.sh passes the real values from
# ln3d_pipeline/config/cluster_settings.py as explicit sbatch CLI
# overrides instead.
#
# Usage: sbatch stage_b_prepare_farm.sh --run-dir <RUN_DIR> --max-rounds <N>
set -euo pipefail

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
source "$VENV_PATH/bin/activate"

python -m ln3d_pipeline.prepare_farm "$@" --chain-stage-c
