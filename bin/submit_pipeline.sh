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
# With an executor that has no scheduler -- `local` or `parallel`, on a
# workstation -- there is nothing to submit to, so this runs every stage
# itself instead and stays in the foreground until the QA report is written. Start it
# under nohup or tmux for anything long. Which executor is used is the
# `executor` setting (LN3DP_EXECUTOR, or --executor here); `auto` picks
# META-Farm, then plain Slurm, then local -- see ln3d_pipeline/executors.
#
# Usage: bin/submit_pipeline.sh <input-database> --label NAME [--max-rounds N]
#                               [--sql-query FILE] [--output-format FORMAT]
#                               [--executor auto|metafarm|slurm|local|parallel]
#
# --materialize-inputs makes each batch rebuild its own YAML inputs in
# $SLURM_TMPDIR at run time instead of Stage A writing every case's up
# front. That is one inode per case saved for the life of the run. A large
# run wants this AND --output-format sqlite: they address the two halves of
# the same file-count problem, and ln3dp-estimate reports the arithmetic.
#
# --output-format is sqlite, zip or files (default: files). Anything but
# files puts predicted structures in containers instead of one file each,
# which is what makes a run of several hundred thousand cases fit inside a
# million-file quota. Exported rather than passed as a flag because Stages
# C and D need the same answer and sbatch carries the environment forward:
# a run that aggregated in round 1 and did not in round 2 would scatter its
# structures across two incompatible stores.
#
# <input-database> is a .csv/.tsv/.json/.xml/.xlsx file, or a connection
# string such as mysql+pymysql://user@host/dbname, which also needs
# --sql-query. Never put a password in the connection string on a shared
# machine -- use LN3DP_DB_PASSWORD or LN3DP_DB_PASSWORD_FILE.
#
# Prints one line of JSON on success:
#   {"run_id": "...", "run_dir": "...", "round_1_job_ids": ["...", "..."], "state_file": "..."}
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

INPUT_DB=""
LABEL=""
MAX_ROUNDS=""
SQL_QUERY=""
OUTPUT_FORMAT=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --label) LABEL="$2"; shift 2 ;;
    --max-rounds) MAX_ROUNDS="$2"; shift 2 ;;
    --sql-query) SQL_QUERY="$2"; shift 2 ;;
    --output-format) OUTPUT_FORMAT="$2"; shift 2 ;;
    --materialize-inputs) export LN3DP_MATERIALIZE_INPUTS=1; shift ;;
    --executor) export LN3DP_EXECUTOR="$2"; shift 2 ;;
    *) INPUT_DB="$1"; shift ;;
  esac
done

if [[ -z "$INPUT_DB" || -z "$LABEL" ]]; then
  echo "Usage: $0 <input-database> --label NAME [--max-rounds N] [--output-format sqlite|zip|files] [--materialize-inputs] [--executor NAME]" >&2
  exit 1
fi
if [[ -n "$OUTPUT_FORMAT" ]]; then
  case "$OUTPUT_FORMAT" in
    sqlite|zip|files) export LN3DP_OUTPUT_FORMAT="$OUTPUT_FORMAT" ;;
    *) echo "--output-format must be sqlite, zip or files (got: $OUTPUT_FORMAT)" >&2; exit 1 ;;
  esac
fi
# A connection string is not a file, so only path-shaped inputs are checked
# for existence here. An unreachable database fails in Stage A instead, where
# the error can actually say why.
if [[ "$INPUT_DB" != *"://"* && ! -f "$INPUT_DB" ]]; then
  echo "Input database not found: $INPUT_DB" >&2
  exit 1
fi
if [[ "$INPUT_DB" == *"://"* && -z "$SQL_QUERY" ]]; then
  echo "$INPUT_DB is a database connection string; pass --sql-query FILE too." >&2
  exit 1
fi

# python3 here deliberately, not the venv's python: nothing before the
# module load below needs the framework or its dependencies, only the
# stdlib, and the venv/modules aren't loaded yet at this point.
# Captured first, then evaluated: `eval "$(cmd)"` discards cmd's exit
# status, so a config file this cannot read would reach `module load
# $MODULES` with nothing set and fail there instead, naming a variable
# rather than the file. Python has already said what is wrong on stderr.
SETTINGS="$(python3 -m ln3d_pipeline.print_settings)" || exit 1
eval "$SETTINGS"
MAX_ROUNDS="${MAX_ROUNDS:-$DEFAULT_MAX_ROUNDS}"

# An empty provider name means one was named explicitly and is not usable
# here. Fail now, before Stage A spends a job on YAMLs that could never be
# folded -- and say where the explanation is rather than guessing at it.
if [[ -z "${MSA_PROVIDER_NAME:-}" ]]; then
  echo "[submit_pipeline] LN3DP_MSA_PROVIDER names a provider that cannot run here. Run ln3dp-doctor for the remedy." >&2
  exit 1
fi
# Likewise for the executor: empty means the one named, or every one `auto`
# tried, cannot run here.
if [[ -z "${EXECUTOR:-}" ]]; then
  echo "[submit_pipeline] no usable executor (LN3DP_EXECUTOR=${LN3DP_EXECUTOR:-auto}). Run ln3dp-doctor to see what each needs." >&2
  exit 1
fi

RUN_ID="${LABEL}-$(date +%Y%m%d-%H%M%S)"
RUN_DIR="$(python3 -c "from ln3d_pipeline.config.cluster_settings import RUNS_ROOT; print(RUNS_ROOT)")/$RUN_ID"
mkdir -p "$RUN_DIR"

echo "[submit_pipeline] run_id=$RUN_ID run_dir=$RUN_DIR max_rounds=$MAX_ROUNDS output_format=$OUTPUT_FORMAT materialize_inputs=${LN3DP_MATERIALIZE_INPUTS:-0} executor=$EXECUTOR" >&2
if [[ "$EXECUTOR_HAS_SCHEDULER" != "1" ]]; then
  echo "[submit_pipeline] $EXECUTOR has no scheduler: every stage runs here, in the foreground, until the QA report is written." >&2
fi

# --- Stage A: filter + generate YAMLs (blocks; short, CPU-only) ---
# -o keeps SLURM's job output with the run it belongs to. Without it every
# stage writes slurm-<jobid>.out into whatever directory the submission
# happened in -- here the repository root, which then accumulates a stray
# file per job, far from the run that produced it.
mkdir -p "$RUN_DIR/logs"
if [[ "$EXECUTOR_HAS_SCHEDULER" == "1" ]]; then
  sbatch --wait \
    -A "$SLURM_ACCOUNT" -t "$RUNTIME_STAGE_A" --mail-user="$MAIL_USER" --mail-type=FAIL \
    -o "$RUN_DIR/logs/stage_a-%j.out" \
    slurm/stage_a_generate_yamls.sh "$RUN_DIR" "$INPUT_DB" "$SQL_QUERY"
else
  # The same script the job runs, run here. `|| true` so a failure reaches
  # the check below and gets its message, rather than ending this script
  # at the pipe with none.
  bash slurm/stage_a_generate_yamls.sh "$RUN_DIR" "$INPUT_DB" "$SQL_QUERY" 2>&1 \
    | tee "$RUN_DIR/logs/stage_a.out" || true
fi

if [[ ! -f "$RUN_DIR/stage_a.SUCCESS" ]]; then
  echo "[submit_pipeline] Stage A did not report success; aborting. Check $RUN_DIR/stage_a_stats.json and slurm logs." >&2
  exit 1
fi

# From here the run is pinned to the settings Stage A recorded. This covers
# two things at once: the login-node work below, each piece of which is a
# fresh process that would otherwise resolve settings again; and every job
# submitted from here, since Slurm exports the submitting environment by
# default, so the pin reaches Stage B, the farm, and the stages those chain
# in turn. Each of those scripts also pins itself, for when one is run by
# hand -- see slurm/pin_run_settings.sh for why any of this is needed.
if [[ -f "$RUN_DIR/settings.toml" ]]; then
  export LN3DP_CONFIG="$RUN_DIR/settings.toml"
  echo "[submit_pipeline] settings pinned to $LN3DP_CONFIG" >&2
fi

# --- Structure provisioning (login node: needs internet, and must run
# --- BEFORE MSA precompute so the folding cases it writes get alignments) ---
#
# Both halves of that slot are forced. Retrieval needs the internet and
# Stage A runs under sbatch on a compute node, which has none. The folding
# cases this writes need MSAs, and precompute runs next -- writing them any
# later would leave them with no alignment and no way to build one.
#
# A no-op unless some row routes to a docking backend, so it costs nothing
# for an ordinary run.
# Empty on a site with no module system, where MODULES is set to "" and
# the environment is whatever the caller already has. Unguarded, `module
# load` with no arguments fails and takes the whole script with it.
if [[ -n "${MODULES:-}" ]]; then
  module load $MODULES
fi
source "$VENV_PATH/bin/activate"

python -m ln3d_pipeline.structure_provision --run-dir "$RUN_DIR" || \
  echo "[submit_pipeline] structure provisioning failed -- any docking cases will be reported as failures in Stage D." >&2

# --- MSA precompute + patch (login node has internet; compute nodes don't) ---
# The MSA cache is packed into a container only when inputs are
# materialised, and never otherwise. Without materialisation the YAMLs on
# disk are patched to point at loose <msa_key>.{csv,a3m} files, so packing them
# away would leave every case pointing at a path that is not there -- and
# boltz would run them with no alignment at all rather than fail.
MSA_FORMAT=files
if [[ "${LN3DP_MATERIALIZE_INPUTS:-0}" == "1" ]]; then
  case "$OUTPUT_FORMAT" in
    zip) MSA_FORMAT=zip ;;
    *)   MSA_FORMAT=sqlite ;;
  esac
fi

# A local search is the opposite of the web service on every axis: no
# network, many cores, a lot of memory, hours of it. So it does not run
# here at all -- it becomes its own job, and Stage B is held behind it
# because Stage B reads the failure log to decide which cases to exclude.
# Everything after that point is submitted rather than run, so this script
# exits with the run safely in the queue.
#
# With no scheduler there is no compute node to send it to: this machine is
# the compute node, so the search runs here, below, like the web service.
if [[ "$MSA_NEEDS_COMPUTE_NODE" == "1" && "$EXECUTOR_HAS_SCHEDULER" == "1" ]]; then
  echo "[submit_pipeline] MSA provider $MSA_PROVIDER_NAME needs a compute node: submitting the MSA stage as a job, with Stage B held behind it." >&2

  MSA_JOB_ID="$(sbatch --parsable \
    -A "$SLURM_ACCOUNT" -t "$RUNTIME_STAGE_MSA" \
    --cpus-per-task="$MSA_JOB_CPUS" --mem="$MSA_JOB_MEM" \
    --mail-user="$MAIL_USER" --mail-type=FAIL \
    -o "$RUN_DIR/logs/stage_msa-%j.out" \
    slurm/stage_msa_precompute.sh "$RUN_DIR" "$MSA_FORMAT")"

  # afterok here, unlike everywhere else in this chain, and deliberately:
  # the MSA job already distinguishes "some sequences failed" (exit 1, a
  # normal partial outcome it does not fail on) from "could not run at
  # all" (exit 2+). Only the second kills the dependency, and a farm
  # submitted against an empty MSA cache would fold every case with no
  # alignment rather than fail -- the silent-loss failure mode this
  # project keeps finding.
  STAGE_B_JOB_ID="$(sbatch --parsable \
    --dependency="afterok:${MSA_JOB_ID}" \
    -A "$SLURM_ACCOUNT" -t "$RUNTIME_STAGE_B" \
    --mail-user="$MAIL_USER" --mail-type=FAIL \
    -o "$RUN_DIR/logs/stage_b-%j.out" \
    slurm/stage_b_prepare_farm.sh --run-dir "$RUN_DIR" --max-rounds "$MAX_ROUNDS")"

  RUN_ID="$RUN_ID" RUN_DIR="$RUN_DIR" MSA_JOB_ID="$MSA_JOB_ID" STAGE_B_JOB_ID="$STAGE_B_JOB_ID" EXECUTOR="$EXECUTOR" python -c "
import json, os
print(json.dumps({
    'run_id': os.environ['RUN_ID'],
    'run_dir': os.environ['RUN_DIR'],
    'executor': os.environ['EXECUTOR'],
    # Round 1's farm does not exist yet: Stage B builds and submits it once
    # the MSA job has finished. orchestration_state.json carries its job
    # ids from that point on, which is where a poller should read them.
    'round_1_job_ids': [],
    'msa_job_id': os.environ['MSA_JOB_ID'],
    'stage_b_job_id': os.environ['STAGE_B_JOB_ID'],
    'state_file': os.path.join(os.environ['RUN_DIR'], 'orchestration_state.json'),
}))
"
  exit 0
fi

# A local search run here rather than as a job needs what the MSA job would
# have loaded: mmseqs is a binary on PATH, not a wheel.
if [[ "$MSA_NEEDS_COMPUTE_NODE" == "1" && -n "${MSA_MODULES:-}" ]]; then
  module load $MSA_MODULES
fi

python -m ln3d_pipeline.framework.precompute_msas "$RUN_DIR" --workers "$MSA_PRECOMPUTE_WORKERS" --msa-server-url "$MSA_SERVER_URL" --msa-format "$MSA_FORMAT" || \
  echo "[submit_pipeline] some proteins' MSA precompute failed -- affected cases will be excluded from round 1 (see $RUN_DIR/msa_excluded_subdirs.csv after Stage B)." >&2

# Patching rewrites each YAML to point at the MSA just computed for it.
# With --materialize-inputs there are no YAMLs to rewrite: a batch builds
# its own at run time, by which point the cache above already exists, so the
# real path is written the first time. The stage is not merely skipped as an
# optimisation -- it has nothing to do.
if [[ "${LN3DP_MATERIALIZE_INPUTS:-0}" == "1" ]]; then
  echo "[submit_pipeline] skipping MSA patch: inputs are built per batch, with MSAs resolved at that point." >&2
else
  python -m ln3d_pipeline.framework.patch_msa_references "$RUN_DIR"
fi

# --- Stage B: build + submit round 1's farm, initialize orchestration_state.json ---
# --chain-stage-c: Stage B knows round 1's job ids, so it submits Stage C
# behind them itself. It is the same sbatch either way, and keeping it in
# one place is what lets Stage B also run as a job (above) with nothing on
# a login node left to chain anything.
#
# With no scheduler this one line is the rest of the run: Stage B runs round
# 1, then Stage C and every retry round, then Stage D, all in-process, with
# their progress on stderr. Its stdout is still only the JSON line -- the
# last line, read as such in case anything else ever prints.
STAGE_B_OUTPUT="$(python -m ln3d_pipeline.prepare_farm --run-dir "$RUN_DIR" --max-rounds "$MAX_ROUNDS" --chain-stage-c)"
STAGE_B_OUTPUT="$(printf '%s\n' "$STAGE_B_OUTPUT" | tail -n 1)"
echo "[submit_pipeline] $STAGE_B_OUTPUT" >&2

ROUND_1_JOB_IDS="$(python -c "import json,sys; print(' '.join(json.loads(sys.argv[1])['job_ids']))" "$STAGE_B_OUTPUT")"
if [[ -z "$ROUND_1_JOB_IDS" ]]; then
  echo "[submit_pipeline] Could not determine round 1 job ids from: $STAGE_B_OUTPUT" >&2
  exit 1
fi

RUN_ID="$RUN_ID" RUN_DIR="$RUN_DIR" ROUND_1_JOB_IDS="$ROUND_1_JOB_IDS" EXECUTOR="$EXECUTOR" python -c "
import json, os
print(json.dumps({
    'run_id': os.environ['RUN_ID'],
    'run_dir': os.environ['RUN_DIR'],
    'executor': os.environ['EXECUTOR'],
    'round_1_job_ids': os.environ['ROUND_1_JOB_IDS'].split(),
    # Present and empty: the MSA stage ran inline on this login node, so
    # there was no job to wait for and Stage B is already done.
    'msa_job_id': '',
    'stage_b_job_id': '',
    'state_file': os.path.join(os.environ['RUN_DIR'], 'orchestration_state.json'),
}))
"
