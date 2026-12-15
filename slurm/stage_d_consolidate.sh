#!/bin/bash
#SBATCH -A your-slurm-account
#SBATCH -t 1:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=FAIL,END
#
# Stage D: merge every round's farm results into consolidated/final_results.csv,
# consolidated/structures/, and consolidated/qa_report.csv, and update run_ledger.csv.
# CPU-only, no GPU. Submitted by ln3d_pipeline.orchestrate once no cases
# remain to retry (or max_rounds is reached); see stage_c_orchestrate.sh's
# header for why the #SBATCH directives above are only fallback defaults.
#
# Usage: sbatch [overrides] stage_d_consolidate.sh --run-dir <dir>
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

python -m ln3d_pipeline.consolidate_and_qa "$@"
