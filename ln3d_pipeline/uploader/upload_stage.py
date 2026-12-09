"""
Stage E driver: upload newly-consolidated structures to the public server.

Invoked by slurm/stage_e_upload.sh as:
    python -m ln3d_pipeline.uploader.upload_stage --run-dir <RUN_DIR> [--uploader dryrun|rest]

Reads consolidated/final_results.csv, filters out pairs already present in
the cross-run uploaded_registry.csv (keyed by (DrugBank ID, UniProt ID), not
cif_path, so a re-run or a corrected structure for the same pair is handled
deliberately rather than by accident), and calls the selected uploader once
per remaining SUCCESS row.

Defaults to the dry-run uploader: there is no API key yet, so a real
upload is only ever run explicitly with --uploader rest once one exists.
"""

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

from ln3d_pipeline import aggregate
from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.run_ledger import UploadRegistry
from ln3d_pipeline.schema import LIGAND_ID_COLUMN, TARGET_ID_COLUMN
from ln3d_pipeline.uploader.dry_run import DryRunUploader


def _build_uploader(kind: str, run_dir: Path):
    if kind == "dryrun":
        return DryRunUploader(run_dir / "would_upload.csv")
    if kind == "rest":
        # Deferred import: requires REST_UPLOADER_BASE_URL / REST_UPLOADER_API_KEY
        # to be set once the public server and API key exist (see
        # external_trigger/README.md); not needed at all for dryrun.
        import os

        from ln3d_pipeline.uploader.rest import RestUploader

        base_url = os.environ.get("REST_UPLOADER_BASE_URL")
        api_key = os.environ.get("REST_UPLOADER_API_KEY")
        if not base_url or not api_key:
            raise RuntimeError(
                "REST_UPLOADER_BASE_URL and REST_UPLOADER_API_KEY must be set "
                "in the environment to use --uploader rest."
            )
        return RestUploader(base_url, api_key)
    raise ValueError(f"Unknown uploader kind: {kind!r}")


def run(run_dir: Path, uploader_kind: str) -> None:
    run_dir = Path(run_dir)
    final_results_path = run_dir / "consolidated" / "final_results.csv"
    uploaded_log_path = run_dir / "uploaded.csv"

    registry = UploadRegistry(cluster_settings.UPLOAD_REGISTRY_PATH)
    uploader = _build_uploader(uploader_kind, run_dir)

    if not uploader.healthcheck():
        raise RuntimeError(f"Uploader ({uploader_kind}) failed healthcheck; aborting Stage E.")

    n_uploaded = 0
    n_skipped_already_uploaded = 0
    n_skipped_not_success = 0

    uploaded_log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(final_results_path, newline="") as f, open(uploaded_log_path, "w", newline="") as log_f:
        reader = csv.DictReader(f)
        log_writer = csv.writer(log_f)
        log_writer.writerow([LIGAND_ID_COLUMN, TARGET_ID_COLUMN, "remote_id", "status", "message"])

        for row in reader:
            ligand_id, target_id = row[LIGAND_ID_COLUMN], row[TARGET_ID_COLUMN]
            cif_path = row.get("cif_path")

            if not cif_path:
                n_skipped_not_success += 1
                continue
            if registry.is_uploaded(ligand_id, target_id):
                n_skipped_already_uploaded += 1
                continue

            # An uploader opens the structure to send it, so an aggregated
            # run's locator is turned back into a file for the length of the
            # call -- one at a time, which is all an upload needs.
            with aggregate.as_file(cif_path, row.get("structure_format", "")) as path:
                result = uploader.upload(path, row)
            status = "SUCCESS" if result.success else "FAILED"
            log_writer.writerow([ligand_id, target_id, result.remote_id or "", status, result.message])

            registry.set(
                ligand_id, target_id,
                remote_id=result.remote_id or "",
                uploaded_at=datetime.now(timezone.utc).isoformat(),
                status=status,
                run_id=run_dir.name,
            )
            if result.success:
                n_uploaded += 1

    registry.save()
    print(
        f"Stage E ({uploader_kind}): {n_uploaded} uploaded, "
        f"{n_skipped_already_uploaded} already uploaded, "
        f"{n_skipped_not_success} skipped (no structure)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--uploader", choices=["dryrun", "rest"], default="dryrun")
    args = parser.parse_args()
    run(args.run_dir, args.uploader)


if __name__ == "__main__":
    sys.exit(main())
