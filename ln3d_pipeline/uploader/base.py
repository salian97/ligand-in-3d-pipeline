"""
Generic uploader interface for the future public-server integration.

The target server's API (protocol, auth scheme, payload shape) is unknown
until a private API key and its documentation arrive. This interface is
deliberately narrow so a real implementation (RestUploader) can be filled
in later without touching Stage E or anything upstream of it.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Protocol


@dataclass
class UploadResult:
    success: bool
    remote_id: Optional[str] = None
    http_status: Optional[int] = None
    message: str = ""
    raw_response: Optional[str] = None  # kept for audit/debug logging, not parsed further


class Uploader(Protocol):
    def healthcheck(self) -> bool:
        """Cheap connectivity/credential check, run once before a batch of
        uploads rather than per-row."""
        ...

    def upload(self, cif_path: Path, metadata: dict) -> UploadResult:
        """
        Upload one structure. metadata is one row of consolidated/
        final_results.csv as a dict (DrugBank ID, UniProt ID, and every
        DrugBank/result/QA column for that pair).

        Must be side-effect-free on failure (no partial remote state) and
        safe to call twice for the same pair — idempotency/dedup against
        already-uploaded pairs is the caller's job (Stage E, via
        run_ledger.UploadRegistry), not this method's.
        """
        ...
