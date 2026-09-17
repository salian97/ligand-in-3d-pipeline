#!/bin/bash
#SBATCH -A your-slurm-account
#SBATCH -t 0:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --mail-user=you@example.edu
#SBATCH --mail-type=FAIL
#
# Stage A: filter the input CSV and generate Boltz-2 YAML inputs.
# CPU-only, no GPU requested. Invoked by bin/submit_pipeline.sh with
# `sbatch --wait`, so it must exit non-zero on any real failure -- a
# silent partial success here would let the pipeline proceed into MSA
# precompute against an incomplete/wrong YAML set.
#
# Usage: sbatch --wait stage_a_generate_yamls.sh <RUN_DIR> <INPUT_CSV>
set -euo pipefail

RUN_DIR="$1"
INPUT_CSV="$2"

module load python/3.11.5 gcc rdkit/2024.09.6 python-build-bundle/2026a
source ~/projects/your-slurm-account/Serag/envs/drugbank-in-3d/bin/activate

cd "$(dirname "${BASH_SOURCE[0]}")/.."
python -m drugbank_pipeline.generate_yamls --run-dir "$RUN_DIR" --input-csv "$INPUT_CSV"
