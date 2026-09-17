#!/bin/bash
#SBATCH -A your-slurm-account
#SBATCH -t 0:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --mail-user=you@example.edu
#SBATCH --mail-type=FAIL
#
# Stage C: classify a round's outcomes and either submit Stage D or the
# next retry round. No GPU, minimal resources -- this only reads
# STATUSES/table.dat and submits further jobs, it does not itself run
# Boltz. Submitted by drugbank_pipeline.orchestrate itself (self-chaining),
# with -A/-t/--mail-* passed as explicit sbatch overrides sourced from
# config/cluster_settings.py -- see drugbank_pipeline/print_settings.py for
# why the #SBATCH directives above are only fallback defaults, not the
# actual source of truth.
#
# Usage: sbatch [overrides] stage_c_orchestrate.sh --run-dir <dir> --round N --max-rounds M
set -euo pipefail

# meta-farm is required here (not just at Stage B): this script may build
# and submit the next retry round's farm via submit.run.
module load python/3.11.5 gcc rdkit/2024.09.6 python-build-bundle/2026a meta-farm
source ~/projects/your-slurm-account/Serag/envs/drugbank-in-3d/bin/activate

cd "$SLURM_SUBMIT_DIR"  # NOT ${BASH_SOURCE[0]}-based: Slurm executes a COPY of this script from a spool dir, so that would resolve to the wrong place. SLURM_SUBMIT_DIR is set by Slurm to wherever sbatch was invoked from (always the repo root -- bin/submit_pipeline.sh and slurm_utils.submit_sbatch both cd there first).
python -m drugbank_pipeline.orchestrate "$@"
