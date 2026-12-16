#!/bin/bash
#SBATCH -A your-slurm-account
#SBATCH -t 0:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=FAIL,END
#
# Stage E: upload newly-consolidated structures to a public server.
# NOT auto-chained after Stage D -- submit this explicitly (or have an
# external trigger submit it) once a run's QA report has been reviewed.
# Defaults to the dry-run uploader; pass --uploader rest (and set
# REST_UPLOADER_BASE_URL / REST_UPLOADER_API_KEY) once a real API key and
# its documentation are available.
#
# Usage: sbatch [overrides] stage_e_upload.sh --run-dir <dir> [--uploader dryrun|rest]
set -euo pipefail

# NOT ${BASH_SOURCE[0]}-based: Slurm executes a COPY of this script from a
# spool dir, so that would resolve to the wrong place. SLURM_SUBMIT_DIR is
# set by Slurm to wherever sbatch was invoked from (always the repo root --
# bin/submit_pipeline.sh and slurm_utils.submit_sbatch both cd there first).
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

python -m ln3d_pipeline.uploader.upload_stage "$@"
