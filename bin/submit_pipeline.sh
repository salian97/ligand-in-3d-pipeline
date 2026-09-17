#!/bin/bash
# Entry point for a full, hands-off pipeline run: filter + generate YAMLs,
# precompute + patch MSAs, build and submit round 1's META-Farm, then chain
# Stage C (retry loop) and eventually Stage D (consolidation) via native
# SLURM job dependencies -- no polling loop, nothing left running on the
# login node after this script exits.
#
# Run on a login node (this is also what an external trigger, once it
# exists, would invoke over SSH -- see external_trigger/README.md).
#
# Usage: bin/submit_pipeline.sh <input.csv> --label NAME [--max-rounds N]
#
# Prints one line of JSON on success:
#   {"run_id": "...", "run_dir": "...", "round_1_job_ids": ["...", "..."], "state_file": "..."}
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# The boltz2_framework submodule's own repo root already contains a package
# subdirectory also named boltz2_framework, so the real package is nested at
# $REPO_ROOT/boltz2_framework/boltz2_framework -- this is needed for the
# direct `python -m boltz2_framework.*` calls below (drugbank_pipeline's own
# __init__.py already does the equivalent for anything imported through it).
export PYTHONPATH="$REPO_ROOT/boltz2_framework${PYTHONPATH:+:$PYTHONPATH}"

INPUT_CSV=""
LABEL=""
MAX_ROUNDS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --label) LABEL="$2"; shift 2 ;;
    --max-rounds) MAX_ROUNDS="$2"; shift 2 ;;
    *) INPUT_CSV="$1"; shift ;;
  esac
done

if [[ -z "$INPUT_CSV" || -z "$LABEL" ]]; then
  echo "Usage: $0 <input.csv> --label NAME [--max-rounds N]" >&2
  exit 1
fi
if [[ ! -f "$INPUT_CSV" ]]; then
  echo "Input CSV not found: $INPUT_CSV" >&2
  exit 1
fi

# python3 here deliberately, not the venv's python: nothing before the
# module load below needs boltz2_framework or its dependencies, only the
# stdlib, and the venv/modules aren't loaded yet at this point.
eval "$(python3 -m drugbank_pipeline.print_settings)"
MAX_ROUNDS="${MAX_ROUNDS:-$DEFAULT_MAX_ROUNDS}"

RUN_ID="${LABEL}-$(date +%Y%m%d-%H%M%S)"
RUN_DIR="$(python3 -c "from config.cluster_settings import RUNS_ROOT; print(RUNS_ROOT)")/$RUN_ID"
mkdir -p "$RUN_DIR"

echo "[submit_pipeline] run_id=$RUN_ID run_dir=$RUN_DIR max_rounds=$MAX_ROUNDS" >&2

# --- Stage A: filter + generate YAMLs (blocks; short, CPU-only) ---
sbatch --wait \
  -A "$SLURM_ACCOUNT" -t "$RUNTIME_STAGE_A" --mail-user="$MAIL_USER" --mail-type=FAIL \
  slurm/stage_a_generate_yamls.sh "$RUN_DIR" "$INPUT_CSV"

if [[ ! -f "$RUN_DIR/stage_a.SUCCESS" ]]; then
  echo "[submit_pipeline] Stage A did not report success; aborting. Check $RUN_DIR/stage_a_stats.json and slurm logs." >&2
  exit 1
fi

# --- MSA precompute + patch (login node has internet; compute nodes don't) ---
module load $MODULES
source "$VENV_PATH/bin/activate"

python -m boltz2_framework.precompute_msas "$RUN_DIR" --workers "$MSA_PRECOMPUTE_WORKERS" --msa-server-url "$MSA_SERVER_URL" || \
  echo "[submit_pipeline] some proteins' MSA precompute failed -- affected cases will be excluded from round 1 (see $RUN_DIR/msa_excluded_subdirs.csv after Stage B)." >&2

python -m boltz2_framework.patch_msa_references "$RUN_DIR"

# --- Stage B: build + submit round 1's farm, initialize orchestration_state.json ---
STAGE_B_OUTPUT="$(python -m drugbank_pipeline.prepare_farm --run-dir "$RUN_DIR" --max-rounds "$MAX_ROUNDS")"
echo "[submit_pipeline] $STAGE_B_OUTPUT" >&2

ROUND_1_JOB_IDS="$(python -c "import json,sys; print(' '.join(json.loads(sys.argv[1])['job_ids']))" "$STAGE_B_OUTPUT")"
if [[ -z "$ROUND_1_JOB_IDS" ]]; then
  echo "[submit_pipeline] Could not determine round 1 job ids from: $STAGE_B_OUTPUT" >&2
  exit 1
fi
DEP_LIST="$(echo "$ROUND_1_JOB_IDS" | tr ' ' ':')"

# --- Chain Stage C: classify round 1's outcome once its farm jobs finish ---
sbatch \
  --dependency="afterany:${DEP_LIST}" \
  -A "$SLURM_ACCOUNT" -t "$RUNTIME_STAGE_C" --mail-user="$MAIL_USER" --mail-type=FAIL \
  slurm/stage_c_orchestrate.sh --run-dir "$RUN_DIR" --round 1 --max-rounds "$MAX_ROUNDS" \
  > /dev/null

RUN_ID="$RUN_ID" RUN_DIR="$RUN_DIR" ROUND_1_JOB_IDS="$ROUND_1_JOB_IDS" python -c "
import json, os
print(json.dumps({
    'run_id': os.environ['RUN_ID'],
    'run_dir': os.environ['RUN_DIR'],
    'round_1_job_ids': os.environ['ROUND_1_JOB_IDS'].split(),
    'state_file': os.path.join(os.environ['RUN_DIR'], 'orchestration_state.json'),
}))
"
