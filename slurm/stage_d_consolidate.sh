#!/bin/bash
#SBATCH -A your-slurm-account
#SBATCH -t 1:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --mail-user=you@example.edu
#SBATCH --mail-type=FAIL,END
#
# Stage D: merge every round's farm results into consolidated/final_results.csv,
# consolidated/cif/, and consolidated/qa_report.csv, and update run_ledger.csv.
# CPU-only, no GPU. Submitted by drugbank_pipeline.orchestrate once no cases
# remain to retry (or max_rounds is reached); see stage_c_orchestrate.sh's
# header for why the #SBATCH directives above are only fallback defaults.
#
# Usage: sbatch [overrides] stage_d_consolidate.sh --run-dir <dir>
set -euo pipefail

module load python/3.11.5 python-build-bundle/2026a
source ~/projects/your-slurm-account/Serag/envs/drugbank-in-3d/bin/activate

cd "$SLURM_SUBMIT_DIR"  # NOT ${BASH_SOURCE[0]}-based: Slurm executes a COPY of this script from a spool dir, so that would resolve to the wrong place. SLURM_SUBMIT_DIR is set by Slurm to wherever sbatch was invoked from (always the repo root -- bin/submit_pipeline.sh and slurm_utils.submit_sbatch both cd there first).
python -m drugbank_pipeline.consolidate_and_qa "$@"
