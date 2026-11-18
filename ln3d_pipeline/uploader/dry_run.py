"""
Default uploader: exercises the entire Stage E plumbing (registry updates,
dedupe-by-pair) with zero external risk, before any API key exists.
"""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from ln3d_pipeline.schema import LIGAND_ID_COLUMN, TARGET_ID_COLUMN
from ln3d_pipeline.uploader.base import UploadResult


class DryRunUploader:
    def __init__(self, would_upload_path: Path):
        self.would_upload_path = Path(would_upload_path)
        self.would_upload_path.parent.mkdir(parents=True, exist_ok=True)
        self._wrote_header = self.would_upload_path.exists()

    def healthcheck(self) -> bool:
        return True

    def upload(self, cif_path: Path, metadata: dict) -> UploadResult:
        row = {
            "cif_path": str(cif_path),
            "metadata_json": json.dumps(metadata, default=str),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with open(self.would_upload_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not self._wrote_header:
                writer.writeheader()
                self._wrote_header = True
            writer.writerow(row)

        ligand_id = metadata.get(LIGAND_ID_COLUMN, "?")
        target_id = metadata.get(TARGET_ID_COLUMN, "?")
        return UploadResult(success=True, remote_id=f"DRYRUN-{ligand_id}-{target_id}")
