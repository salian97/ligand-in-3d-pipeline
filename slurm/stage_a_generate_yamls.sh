#!/bin/bash
#SBATCH -A your-slurm-account
#SBATCH -t 0:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=FAIL
#
# Stage A: filter the input CSV and generate Boltz-2 YAML inputs.
# CPU-only, no GPU requested. Invoked by bin/submit_pipeline.sh with
# `sbatch --wait`, so it must exit non-zero on any real failure -- a
# silent partial success here would let the pipeline proceed into MSA
# precompute against an incomplete/wrong YAML set.
#
# The #SBATCH directives above are only fallback defaults for running this
# script directly -- bin/submit_pipeline.sh passes the real values from
# ln3d_pipeline/config/cluster_settings.py as explicit sbatch CLI overrides instead.
#
# Usage: sbatch --wait stage_a_generate_yamls.sh <RUN_DIR> <INPUT_DB> [SQL_QUERY]
set -euo pipefail

RUN_DIR="$1"
INPUT_DB="$2"
SQL_QUERY="${3:-}"   # only set when INPUT_DB is a database connection string

# NOT ${BASH_SOURCE[0]}-based under Slurm: Slurm executes a COPY of this
# script from a spool dir, so that would resolve to the wrong place.
# SLURM_SUBMIT_DIR is set by Slurm to wherever sbatch was invoked from
# (always the repo root -- bin/submit_pipeline.sh and
# slurm_utils.submit_sbatch both cd there first). Run directly, as an
# executor with no scheduler does, there is no copy and BASH_SOURCE is right.
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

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

if [[ -n "$SQL_QUERY" ]]; then
  python -m ln3d_pipeline.generate_yamls --run-dir "$RUN_DIR" --input-db "$INPUT_DB" --sql-query "$SQL_QUERY"
else
  python -m ln3d_pipeline.generate_yamls --run-dir "$RUN_DIR" --input-db "$INPUT_DB"
fi
