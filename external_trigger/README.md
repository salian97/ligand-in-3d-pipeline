# External trigger contract (not yet deployed)

This directory is scaffolding for a future always-on server — not run on
this HPC cluster, per this project's design decision — that watches
DrugBank for newly-deposited or updated structures, runs this pipeline on
the cluster, and uploads newly-generated structures to a public-facing
server once a private API key is issued. **That server does not exist
yet.** Nothing here is deployed or reachable; `remote_trigger_client.py` is
a stub written against the contract below so whoever builds that server
later has a concrete starting point.

## Why external, not on the cluster

Digital Research Alliance of Canada's shared clusters discourage
persistent, daemon-like processes and cron jobs on login nodes. A
long-running "watch for updates" process belongs on infrastructure that's
meant to run continuously — a lab-owned server — not on a shared login
node. That server also needs somewhere reasonable to hold the private
DrugBank upload API key once it's issued; a shared HPC login node, used by
many researchers, is not that place either.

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
`drugbank_pipeline/schema.py` (`UniProt ID`, `Protein Sequence`,
`DrugBank ID`, `Drug SMILES`, plus any extra DrugBank metadata columns,
which are carried through untouched into the final results).

Returns immediately (it only blocks through the short CPU-only filtering
stage) with:

```json
{"run_id": "...", "run_dir": "...", "round_1_job_ids": ["...", "..."], "state_file": "..."}
```

Everything after that runs unattended on the cluster via chained SLURM job
dependencies — no further interaction is needed until the run reaches a
terminal state.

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

## What the external server still needs to implement itself

None of this is provided by the cluster side — it belongs entirely to
whichever server ends up watching DrugBank:

- **Detecting new/updated DrugBank entries** and turning them into a delta
  CSV in the schema above (`DrugBankDeltaDetector` in
  `remote_trigger_client.py` is where this would live).
- **Deciding when to trigger a run** — e.g. on a schedule, or reacting to a
  DrugBank release notification, once the private API key and its
  documentation clarify what's actually available.
- **Uploading newly-generated structures** to the public server using the
  real API key, once it exists (`DrugBankUploadClient` in
  `remote_trigger_client.py`, or `drugbank_pipeline.uploader.RestUploader`
  run from the cluster's login node instead — see that module's docstring
  for the open question of which of these two ends up being the real
  production path; both implement the same `Uploader` interface so the
  decision doesn't require rework either way).
- **Its own idempotency bookkeeping** — e.g. not re-detecting/re-submitting
  the same DrugBank entries repeatedly. The cluster side already guards
  against re-computing or re-submitting a pair that reached a terminal
  status in a previous run (`run_ledger.csv`, filtering rule 5 in
  `drugbank_pipeline/filtering.py`), but a well-behaved external detector
  shouldn't rely on that as its only line of defense.

## Status

Cluster side: implemented (`bin/submit_pipeline.sh`,
`bin/query_run_status.sh`, and the pipeline they drive).

External server: not started. When it is, `remote_trigger_client.py`'s
`NotImplementedError` stubs are the checklist.
