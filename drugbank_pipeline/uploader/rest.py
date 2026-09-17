"""
Stub REST uploader for the future public-facing DrugBank structure server.

Nothing in this file has been validated against a real endpoint — there is
no API key or API documentation yet. Every assumption below (auth scheme,
payload shape, retry policy, health endpoint) is a placeholder marked TODO;
confirm each against the real docs once they arrive, before flipping Stage
E's --uploader flag from "dryrun" to "rest" for a real run.

Also worth deciding at that point (see the plan's open design question):
the real production upload most plausibly happens from the future external
trigger server after it pulls results back from the cluster (see
external_trigger/remote_trigger_client.py's DrugBankUploadClient), not from
here — in which case this class may end up used mainly for manual testing
from the login node rather than as the primary upload path. It implements
the same Uploader protocol either way, so that decision doesn't require
rework.
"""

import time
from pathlib import Path
from typing import Optional

import requests

from drugbank_pipeline.uploader.base import UploadResult


class RestUploader:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout_s: int = 30,
        max_retries: int = 5,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        # TODO: confirm the real auth header scheme once docs exist.
        self._headers = {"Authorization": f"Bearer {api_key}"}

    def healthcheck(self) -> bool:
        # TODO: confirm the real health/ping endpoint path.
        try:
            resp = requests.get(
                f"{self.base_url}/health", headers=self._headers, timeout=self.timeout_s
            )
            return resp.ok
        except requests.RequestException:
            return False

    def upload(self, cif_path: Path, metadata: dict) -> UploadResult:
        # TODO: confirm the real payload shape. Assumed: multipart upload
        # with the .cif as a file field and metadata as a JSON string field.
        last_error: Optional[str] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                with open(cif_path, "rb") as f:
                    resp = requests.post(
                        f"{self.base_url}/structures",  # TODO: confirm endpoint path
                        headers=self._headers,
                        files={"file": (Path(cif_path).name, f, "chemical/x-cif")},
                        data={"metadata": _json_dumps(metadata)},
                        timeout=self.timeout_s,
                    )
            except requests.RequestException as e:
                last_error = str(e)
                _backoff(attempt)
                continue

            if resp.ok:
                body = _safe_json(resp)
                return UploadResult(
                    success=True,
                    remote_id=body.get("id") if isinstance(body, dict) else None,
                    http_status=resp.status_code,
                    raw_response=resp.text,
                )

            # TODO: confirm which status codes are permanent (client error,
            # don't retry) vs transient (server error/timeout, do retry).
            # Assumed: retry only on 5xx.
            if 400 <= resp.status_code < 500:
                return UploadResult(
                    success=False,
                    http_status=resp.status_code,
                    message=f"Rejected by server (permanent): {resp.status_code}",
                    raw_response=resp.text,
                )

            last_error = f"HTTP {resp.status_code}"
            _backoff(attempt)

        return UploadResult(success=False, message=f"Exhausted retries: {last_error}")


def _backoff(attempt: int) -> None:
    time.sleep(min(2 ** attempt, 30))


def _json_dumps(metadata: dict) -> str:
    import json

    return json.dumps(metadata, default=str)


def _safe_json(resp) -> dict:
    try:
        return resp.json()
    except ValueError:
        return {}
