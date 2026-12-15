# External trigger contract

This directory defines the interface for an always-on server — separate
from this HPC cluster, by design — that watches DrugBank for
newly-deposited or updated structures, runs this pipeline on the cluster,
and uploads newly-generated structures to a public-facing server using a
private API key. `remote_trigger_client.py` is a stub written against the
contract below, giving a concrete starting point for implementing that
server.

## Why external, not on the cluster

Digital Research Alliance of Canada's shared clusters discourage
persistent, daemon-like processes and cron jobs on login nodes. A
long-running "watch for updates" process belongs on infrastructure that's
meant to run continuously — a lab-owned server — not on a shared login
node. That server also needs somewhere reasonable to hold the private
DrugBank upload API key; a shared HPC login node, used by many
researchers, is not that place either.

## The contract

The cluster side of this pipeline exposes exactly two entry points. Both
are plain scripts, invocable over SSH, that print one line of JSON to
stdout and return:

### 1. Submit a run

```
bin/submit_pipeline.sh <path-to-delta-csv> --label <name> [--max-rounds N]
```

`<path-to-delta-csv>` must already be on the cluster (pushed there first,
e.g. via `scp`/`rsync`) and match the 4-column schema in
`ln3d_pipeline/schema.py` (`UniProt ID`, `Protein Sequence`,
`DrugBank ID`, `Drug SMILES`, plus any extra DrugBank metadata columns,
which are carried through untouched into the final results).

Returns immediately (it only blocks through the short CPU-only filtering
stage) with:

```json
{"run_id": "...", "run_dir": "...", "round_1_job_ids": ["...", "..."],
 "msa_job_id": "", "stage_b_job_id": "", "state_file": "..."}
```

Everything after that runs unattended on the cluster via chained SLURM job
dependencies — no further interaction is needed until the run reaches a
terminal state.

Every key is always present, and which ones are populated says how the run
was shaped. With the default ColabFold MSA server, alignments are computed
inline before this returns, so `round_1_job_ids` lists round 1's farm jobs
and both job-id fields are empty. With a local MMseqs2 search the MSA stage
is itself a job and Stage B is held behind it, so round 1's farm does not
exist yet: `round_1_job_ids` is empty and `msa_job_id`/`stage_b_job_id`
carry the two jobs that will create it.

**A caller should therefore not treat an empty `round_1_job_ids` as a
failure.** Poll `bin/query_run_status.sh` or read `state_file`, which carries
every round's job ids as they are submitted. The command above is the
contract; the job ids are a convenience.

### 2. Check status / pull results

```
bin/query_run_status.sh <run_id>
```

Returns:

```json
{"status": "RUNNING", "n_success": 0, "n_failed": 0, "consolidated_dir": null}
```

`status` is one of `RUNNING`, `DONE`, `DONE_WITH_FAILURES`, or
`MAX_ROUNDS_REACHED`. Once it's one of the three terminal values,
`consolidated_dir` points at the run's `consolidated/` directory
(`final_results.csv`, `qa_report.csv`, `cif/`), which the external server
should `rsync`/`scp` back for its own records and for the upload step.

## What the external server is responsible for

None of this is provided by the cluster side — it belongs entirely to
whichever server ends up watching DrugBank:

- **Detecting new/updated DrugBank entries** and turning them into a delta
  CSV in the schema above (`DrugBankDeltaDetector` in
  `remote_trigger_client.py` is where this would live).
- **Deciding when to trigger a run** — e.g. on a schedule, or reacting to a
  DrugBank release notification.
- **Uploading newly-generated structures** to the public server using the
  private API key (`DrugBankUploadClient` in `remote_trigger_client.py`,
  or `ln3d_pipeline.uploader.RestUploader` run from the cluster's login
  node instead — see that module's docstring for the open question of
  which of these two ends up being the production path; both implement the
  same `Uploader` interface so the decision doesn't require rework either
  way).
- **Its own idempotency bookkeeping** — e.g. not re-detecting/re-submitting
  the same DrugBank entries repeatedly. The cluster side already guards
  against re-computing or re-submitting a pair that reached a terminal
  status in a previous run (`run_ledger.csv`, filtering rule 5 in
  `ln3d_pipeline/filtering.py`), but a well-behaved external detector
  shouldn't rely on that as its only line of defense.

## Status

Cluster side: implemented (`bin/submit_pipeline.sh`,
`bin/query_run_status.sh`, and the pipeline they drive), and validated
end-to-end including real GPU structure prediction.

External server: `remote_trigger_client.py`'s `NotImplementedError` stubs
are the implementation checklist.
