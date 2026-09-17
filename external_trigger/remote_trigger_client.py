"""
Stub client for the future always-on server that watches DrugBank for new
structures and drives this pipeline remotely.

NOT deployed. That server doesn't exist yet (no host, no credentials, no
API key for the public upload endpoint). This module exists so that once
it does, whoever builds it has a concrete, already-thought-through contract
to implement against, matching the cluster-side entry points this project
already provides (bin/submit_pipeline.sh, bin/query_run_status.sh).

See external_trigger/README.md for the plain-language version of this
contract.
"""

from pathlib import Path
from typing import Optional


class ClusterConnection:
    """
    SSH-based client for a Nibi login node. host/user/key_path are
    unconfigured placeholders — fill in once the external server exists and
    has been granted SSH access to a login node under this project's
    account.
    """

    def __init__(self, host: str, user: str, key_path: str, remote_repo_path: str):
        self.host = host
        self.user = user
        self.key_path = key_path
        self.remote_repo_path = remote_repo_path

    def push_delta_csv(self, local_csv: Path, label: str) -> str:
        """
        scp/rsync a locally-detected delta CSV (new/updated DrugBank
        entries, in this pipeline's 4-required-column schema — see
        drugbank_pipeline.schema) to the cluster.

        Returns the remote path the CSV was written to, for use as
        submit_pipeline's <csv> argument.
        """
        raise NotImplementedError(
            "TODO: implement once the external server and its SSH access exist. "
            "e.g. `scp -i {self.key_path} {local_csv} {self.user}@{self.host}:<staging_dir>/{label}.csv`"
        )

    def submit_pipeline(self, remote_csv_path: str, label: str, max_rounds: int = 4) -> dict:
        """
        Runs bin/submit_pipeline.sh over SSH and returns its JSON stdout
        ({"run_id", "run_dir", "round_1_job_ids", "state_file"}).
        """
        raise NotImplementedError(
            "TODO: e.g. `ssh -i {self.key_path} {self.user}@{self.host} "
            "'cd {self.remote_repo_path} && bin/submit_pipeline.sh {remote_csv_path} "
            "--label {label} --max-rounds {max_rounds}'`, then json.loads(stdout)."
        )

    def query_status(self, run_id: str) -> dict:
        """
        Runs bin/query_run_status.sh over SSH and returns its JSON stdout
        ({"status", "n_success", "n_failed", "consolidated_dir"}).
        """
        raise NotImplementedError(
            "TODO: e.g. `ssh ... 'cd {self.remote_repo_path} && "
            "bin/query_run_status.sh {run_id}'`, then json.loads(stdout)."
        )

    def pull_results(self, run_id: str, local_dir: Path) -> None:
        """rsync/scp the run's consolidated/ directory back once
        query_status(run_id)["status"] is terminal (DONE, DONE_WITH_FAILURES,
        or MAX_ROUNDS_REACHED)."""
        raise NotImplementedError(
            "TODO: e.g. `rsync -avz -e 'ssh -i {self.key_path}' "
            "{self.user}@{self.host}:<run_dir>/consolidated/ {local_dir}`"
        )


class DrugBankDeltaDetector:
    """
    Poll DrugBank for newly-deposited or updated structures and emit a delta
    CSV matching drugbank_pipeline.schema.REQUIRED_COLUMNS.

    TODO once DrugBank API access/docs exist: implement detect_new_entries.
    Likely needs to track a "last seen" release/version marker persisted
    somewhere on the external server (not on the cluster), and should
    itself avoid re-emitting pairs already SUCCESS/PERMANENT_FAIL in a
    pulled-back copy of run_ledger.csv, as a first line of defense before
    the cluster-side filtering (rule 5) catches the same thing again.
    """

    def detect_new_entries(self) -> Optional[Path]:
        raise NotImplementedError("TODO: implement once DrugBank API access exists.")


class DrugBankUploadClient:
    """
    The real, off-cluster counterpart of drugbank_pipeline.uploader.RestUploader
    -- implements the same Uploader protocol (see
    drugbank_pipeline/uploader/base.py) so upload logic isn't duplicated
    between "upload from the cluster's login node" and "upload from the
    external server after pulling results back". Which of those two ends up
    being the real production path is an open decision (see this project's
    plan) that this symmetry avoids having to commit to early.
    """

    def __init__(self, base_url: str, api_key: str):
        self.base_url = base_url
        self.api_key = api_key

    def healthcheck(self) -> bool:
        raise NotImplementedError("TODO: implement once the public server and API key exist.")

    def upload(self, cif_path: Path, metadata: dict):
        raise NotImplementedError("TODO: implement once the public server and API key exist.")
