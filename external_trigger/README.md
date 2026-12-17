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
bin/submit_pipeline.sh <path-to-delta-file> --label <name> [--max-rounds N]
```

`<path-to-delta-file>` must already be on the cluster (pushed there first,
e.g. via `scp`/`rsync`). It may be CSV, TSV, JSON, XML or Excel, with at
least `Ligand ID`, `Target ID` and `Target Sequence` columns (see
`ln3d_pipeline/schema.py`). The older DrugBank headings, such as
`DrugBank ID` and `UniProt ID`, are accepted as aliases, and any extra
metadata columns are carried through untouched into the final results. The
script's header lists its other options, including reading straight from
MySQL.

Returns once the CPU-only work on the login node is done — filtering, and
with the default ColabFold MSA server, the alignments — with:

```json
{"run_id": "...", "run_dir": "...", "executor": "...",
 "round_1_job_ids": ["...", "..."], "msa_job_id": "", "stage_b_job_id": "",
 "state_file": "..."}
```

`executor` names what is running the cases: `metafarm`, `slurm`, `local`
or `parallel` (see the main README's "Where the cases run"). With
META-Farm or Slurm, everything after this runs unattended on the cluster
via chained Slurm job dependencies — no further interaction is needed until
the run reaches a terminal state. `local` and `parallel` have no scheduler
to hand the run to, so the script runs every stage itself and prints this
line only after the QA report is written; a caller driving a workstation
should not wait on the SSH call.

Every key is always present, and which ones are populated says how the run
was shaped. With the default ColabFold MSA server, alignments are computed
inline before this returns, so `round_1_job_ids` lists round 1's farm jobs
and both job-id fields are empty. With a local MMseqs2 search the MSA stage
is itself a job and Stage B is held behind it, so round 1's farm does not
exist yet: `round_1_job_ids` is empty and `msa_job_id`/`stage_b_job_id`
carry the two jobs that will create it.

**A caller should therefore not treat an empty `round_1_job_ids` as a
failure.** Poll `bin/query_run_status.sh`, which says `UNKNOWN` until Stage B
has run (see below), or read `state_file` once it exists: it carries every
round's job ids as they are submitted. The command above is the
contract; the job ids are a convenience.

### 2. Check status / pull results

```
bin/query_run_status.sh <run_id>
```

Returns:

```json
{"status": "RUNNING", "n_success": 0, "n_failed": 0, "consolidated_dir": null}
```

`status` is one of `UNKNOWN`, `RUNNING`, `DONE`, `DONE_WITH_FAILURES`, or
`MAX_ROUNDS_REACHED`. `UNKNOWN` means the run has no `state_file` yet,
which Stage B writes: a mistyped `run_id`, a run that failed before Stage
B, or — not a failure — a run still waiting on its local MMseqs2 job. Treat
it as a failure only once `stage_b_job_id`, if there was one, has left the
queue.
Once `status` is one of the three terminal values,
`consolidated_dir` points at the run's `consolidated/` directory, which the
external server should `rsync`/`scp` back for its own records and for the
upload step. It holds `final_results.csv`, `qa_report.csv` and the
predicted structures: a `structures/` directory of `.cif` and `.pdb` files,
or a single `structures.sqlite` or `structures.zip` if the run was started
with `--output-format`. `final_results.csv` records where each structure
is, so read locations from it rather than assuming a layout.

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
  or `ln3d_pipeline.uploader.rest.RestUploader` run from the cluster's login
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
