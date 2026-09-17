#!/bin/bash
#SBATCH -A your-slurm-account
#SBATCH -t 0:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --mail-user=you@example.edu
#SBATCH --mail-type=FAIL,END
#
# Stage E: upload newly-consolidated structures to the public server.
# NOT auto-chained after Stage D -- submit this explicitly (or have the
# future external trigger submit it) once a run's QA report has been
# reviewed. Defaults to the dry-run uploader; pass --uploader rest (and set
# REST_UPLOADER_BASE_URL / REST_UPLOADER_API_KEY) only once the real API
# key and its docs exist.
#
# Usage: sbatch [overrides] stage_e_upload.sh --run-dir <dir> [--uploader dryrun|rest]
set -euo pipefail

module load python/3.11.5 python-build-bundle/2026a
source ~/projects/your-slurm-account/Serag/envs/drugbank-in-3d/bin/activate

cd "$SLURM_SUBMIT_DIR"  # NOT ${BASH_SOURCE[0]}-based: Slurm executes a COPY of this script from a spool dir, so that would resolve to the wrong place. SLURM_SUBMIT_DIR is set by Slurm to wherever sbatch was invoked from (always the repo root -- bin/submit_pipeline.sh and slurm_utils.submit_sbatch both cd there first).
python -m drugbank_pipeline.uploader.upload_stage "$@"
