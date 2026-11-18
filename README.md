# drugbank-in-3d

Automated Boltz-2 protein-ligand structure and binding-affinity prediction
pipeline for DrugBank-vs-UniProt pairs, on Digital Research Alliance of
Canada's Nibi cluster. Supply a ligand/target database as CSV, TSV, JSON,
XML or Excel, with at least `Ligand ID`, `Target ID` and `Target Sequence`
columns; the pipeline reads whichever format it is into one canonical
table (`ln3d_pipeline/parsers.py`), filters it, generates Boltz-2
YAML inputs, runs them through META-Farm, retries reason-code-classified
failures automatically (bounded by a round cap), and produces a
consolidated results CSV, an organized `.cif` directory, and a QA report --
without further manual intervention.

This replaces the fully manual process used for the original
`03-06-2026-boltz2-run` (hand-run META-Farm submission, ~6 manual
resubmission rounds, notebook-based failure triage, Excel QA reports). That
historical run is left untouched as a frozen artifact; see
`scripts/migrate_legacy_run.py` for how its outcomes were folded into this
project's `run_ledger.csv` so they're never redundantly recomputed.

## The Boltz-2 framework

The YAML generation and META-Farm orchestration layer lives in
`ln3d_pipeline/framework/`, vendored from the `boltz2-parallel-framework`
repo at tag v1.1.1. It was previously a git submodule; it is now in-tree so
that a plain `git clone` yields a working pipeline and an archived release
contains the whole thing, rather than a commit pointer to a separate
repository. See `docs/framework.md` for its own documentation.

## Environment setup

See `docs/environment.md` for module loads, venv setup, and the two
Boltz-2/RDKit/CUDA environment options (this project defaults to
`python-build-bundle/2026a`, unvalidated for Boltz-2 as of this writing --
read that doc before a real run).

## Running a pipeline

```sh
bin/submit_pipeline.sh path/to/database.csv --label my-run [--max-rounds 4]
```

The database may be `.csv`, `.tsv`, `.json`, `.xml`, `.xlsx` or `.xlsm`.
Headings are matched ignoring case, spaces, underscores and hyphens, so
`Ligand ID`, `ligand_id` and `LIGAND-ID` are the same column, and the
DrugBank-era headings (`DrugBank ID`, `Drug SMILES`, `UniProt ID`,
`Protein Sequence`) are still accepted. Columns the schema does not
recognise are carried through to the results as source metadata.

Prints `{"run_id", "run_dir", "round_1_job_ids", "state_file"}` and returns
immediately (after a short, blocking filtering stage) -- everything else
runs unattended via chained SLURM job dependencies. Check progress with:

```sh
bin/query_run_status.sh <run_id>
```

Once terminal (`DONE`, `DONE_WITH_FAILURES`, or `MAX_ROUNDS_REACHED`), results
are under `<run_dir>/consolidated/`: `final_results.csv` (every input row,
joined with Boltz's result columns), `cif/` (one file per successfully
predicted pair), and `qa_report.csv` (one row per input pair with a
`status` explaining what happened to it -- `SUCCESS`,
`PERMANENT_FAIL_BAD_INPUT`, `PERMANENT_FAIL_OOM`,
`PERMANENT_FAIL_MAX_ROUNDS`, `FILTERED_OUT`, or `FAILED_MSA_PRECOMPUTE`).

To upload newly-generated structures to a public server, once a private
API key is provided:

```sh
sbatch slurm/stage_e_upload.sh --run-dir <run_dir> --uploader rest
```

(defaults to `--uploader dryrun`, which writes what it would have uploaded
to `<run_dir>/would_upload.csv` without contacting anything).

## How a run works

1. **Stage A** (`ln3d_pipeline/generate_yamls.py`) -- reads the input
   database into the canonical `<run_dir>/input.csv`
   (`ln3d_pipeline/parsers.py`), filters it
   (`ln3d_pipeline/filtering.py`: reject sequences containing `.`,
   over-length sequences, RDKit-unparseable SMILES, and pairs already
   settled in `run_ledger.csv`) and generates Boltz-2 YAMLs via
   `ln3d_pipeline.framework.yaml_generator`.
2. MSA precompute + patch (`ln3d_pipeline.framework.precompute_msas`,
   `patch_msa_references`) run from the login node, since compute nodes
   have no internet access.
3. **Stage B** (`ln3d_pipeline/prepare_farm.py`) builds and submits a
   META-Farm batch-mode farm for round 1, excluding any protein whose MSA
   failed to precompute (`msa_excluded_subdirs.csv`).
4. **Stage C** (`ln3d_pipeline/orchestrate.py`) runs once round 1's
   farm finishes: classifies every case via
   `ln3d_pipeline.framework.farm_status` + `config/retry_policy.py`, and either
   submits Stage D or builds and submits the next retry round --
   self-chaining via `sbatch --dependency=afterany:...` up to
   `--max-rounds` times.
5. **Stage D** (`ln3d_pipeline/consolidate_and_qa.py`) merges every
   round's results, organizes `.cif` files, writes `final_results.csv` and
   `qa_report.csv`, and updates `run_ledger.csv`.
6. **Stage E** (`ln3d_pipeline/uploader/upload_stage.py`, invoked
   separately, not auto-chained) uploads newly-consolidated structures.

## Automating this for DrugBank updates

This project exposes a simple contract (`bin/submit_pipeline.sh`,
`bin/query_run_status.sh`) that an always-on server can drive to watch
DrugBank for new structures, run this pipeline automatically, and upload
newly-generated results to a public server -- see `external_trigger/README.md`
for the full contract. A private API key can be provided to enable real
uploads (`ln3d_pipeline/uploader/rest.py`); until then, a dry-run
uploader is used by default so the rest of the pipeline can be exercised
safely.

## Layout

```
config/                  cluster_settings.py (the one file to edit for a
                          different account/resources/paths), retry_policy.py
ln3d_pipeline/        filtering, schema, run_ledger, Stage A-D drivers, uploader/
ln3d_pipeline/framework/  vendored Boltz-2 YAML generation + META-Farm layer
slurm/                    sbatch templates for stages A/C/D/E
bin/                      submit_pipeline.sh, query_run_status.sh
external_trigger/         contract + stub client for the future DrugBank-watcher server
scripts/                  migrate_legacy_run.py, cleanup_boltz_cache.py
docs/                     environment.md, framework.md
tests/                    test_pipeline_smoke, test_framework
```
