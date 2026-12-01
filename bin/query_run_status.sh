#!/bin/bash
# Status query for a pipeline run started by bin/submit_pipeline.sh.
# Read-only; safe to call as often as needed (it just reads a JSON file and
# a CSV, no scheduler interaction) -- the external trigger's own polling
# cadence still shouldn't be tight, but this script itself imposes no
# scheduler load either way.
#
# Usage: bin/query_run_status.sh <run_id>
# Prints: {"status": "RUNNING"|"DONE"|"DONE_WITH_FAILURES"|"MAX_ROUNDS_REACHED",
#          "n_success": int, "n_failed": int, "consolidated_dir": str|null}
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

RUN_ID="${1:?Usage: $0 <run_id>}"
RUN_DIR="$(python3 -c "from ln3d_pipeline.config.cluster_settings import RUNS_ROOT; print(RUNS_ROOT)")/$RUN_ID"

python3 -c "
import json, csv, sys
from pathlib import Path

run_dir = Path(sys.argv[1])
state_file = run_dir / 'orchestration_state.json'
if not state_file.exists():
    print(json.dumps({'status': 'UNKNOWN', 'n_success': 0, 'n_failed': 0, 'consolidated_dir': None}))
    sys.exit(0)

state = json.loads(state_file.read_text())
if not state.get('terminal'):
    print(json.dumps({'status': 'RUNNING', 'n_success': 0, 'n_failed': 0, 'consolidated_dir': None}))
    sys.exit(0)

qa_report = run_dir / 'consolidated' / 'qa_report.csv'
n_success = n_failed = 0
if qa_report.exists():
    with open(qa_report, newline='') as f:
        for row in csv.DictReader(f):
            if row['status'] == 'SUCCESS':
                n_success += 1
            else:
                n_failed += 1

print(json.dumps({
    'status': state['final_status'],
    'n_success': n_success,
    'n_failed': n_failed,
    'consolidated_dir': str(run_dir / 'consolidated'),
}))
" "$RUN_DIR"
