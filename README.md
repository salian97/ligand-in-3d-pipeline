# Ligand-in-3D Pipeline (Ln3DP)

[![tests](https://github.com/salian97/ligand-in-3d-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/salian97/ligand-in-3d-pipeline/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Automated Boltz-2 structure and binding-affinity prediction for
ligand-target complexes at database scale, on Digital Research Alliance of
Canada clusters. Supply a ligand/target database as CSV, TSV, JSON, XML or
Excel, or read one straight out of MySQL, with at least
`Ligand ID`, `Target ID` and `Target Sequence`
columns; the pipeline reads whichever format it is into one canonical
table (`ln3d_pipeline/parsers.py`), filters it, generates Boltz-2
YAML inputs, runs them through META-Farm, retries reason-code-classified
failures automatically (bounded by a round cap), and produces a
consolidated results CSV, an organized structure directory, and a QA report --
without further manual intervention.

Five classes of complex are modelled -- small-molecule, protein-protein,
antibody, protein-DNA and protein-RNA. Binding affinity is predicted for
small-molecule ligands only, because a Boltz-2 affinity binder must be a
`ligand` chain.

DrugBank is the database this pipeline was built and validated against, not
a requirement of it. The bundled examples in `examples/` contain no DrugBank
data at all.

This replaces the fully manual process used for the original
`03-06-2026-boltz2-run` (hand-run META-Farm submission, ~6 manual
resubmission rounds, notebook-based failure triage, Excel QA reports). That
historical run is left untouched as a frozen artifact; see
`scripts/migrate_legacy_run.py` for how its outcomes were folded into this
project's `run_ledger.csv` so they're never redundantly recomputed.

## Scope

This repository is the **core** of the workflow the paper describes:

- reading a ligand/target database as CSV, TSV, JSON, XML, Excel or SQL and
  normalising it to one canonical schema
- free-ligand conformer generation (ETKDGv3 embedding, MMFF94 minimisation)
- Boltz-2 input generation for five classes of complex
- unattended execution on an HPC cluster: META-Farm submission,
  reason-coded retries, consolidation and a QA report

**It does not install or implement the external predictors.** Boltz-2
itself, AlphaFold2 and AlphaFold3, SWISS-MODEL, trRosettaRNA/SimRNA,
HADDOCK3, ProABC-2, AutoDock Vina, and the validation tools (PoseBusters,
DockQ, PRODIGY) are each installed and licensed separately by whoever runs
the pipeline -- AlphaFold3 in particular requires a licence from Google
DeepMind. Where one of them is used, it runs outside this pipeline and its
output is supplied back as an ordinary input, through the same canonical
schema as everything else.

That boundary is deliberate: it keeps the orchestration layer independent
of any single predictor's installation, licensing and hardware demands.
`docs/environment.md` covers the Boltz-2 install this project was built and
validated against.

To see what is usable on your machine and what is missing:

```sh
python -m ln3d_pipeline.doctor    # always works from a checkout
ln3dp-doctor                      # short form, after `pip install -e . --no-deps`
```

It reports every core requirement, every connector and every optional
feature, with the exact command to install anything absent. `--strict` exits
non-zero when something required is missing, for use in a job script.

To see what *your input file* would do, without running anything:

```sh
python -m ln3d_pipeline.check my_pairs.xlsx    # always works from a checkout
ln3dp-check my_pairs.xlsx                      # short form, after `pip install -e .`
ln3dp-check 'mysql+pymysql://user@host/db' --sql-query extract.sql
```

It reports how many pairs would be modelled, how many would be dropped and
why (with example identifiers), which backend each ligand type routes to,
and the sequence-length distribution that drives cost. It writes nothing and
takes seconds, so an unfamiliar database can be checked before a run is
started rather than after one has failed. Exits 0 if at least one pair would
be modelled, 1 otherwise. `--ignore-ledger` counts pairs already settled in
previous runs as runnable; `--filtered-out FILE` writes the full drop list.

It deliberately reuses Stage A's own parsing, type resolution and filter
rules rather than reimplementing them, so its answer cannot drift from what
a real run would do.

`--online` additionally cross-checks each distinct small molecule against
PubChem by InChIKey (paper section 2.2), comparing molecular formula, weight,
InChI and SMILES. It needs internet, so a login node. Two comparisons are
deliberately not literal: molecular weight allows 0.5 Da, so that rounding
between databases passes while a salt form reported against its free base is
flagged; and SMILES are compared only after RDKit canonicalises both sides,
since two toolkits write the same molecule differently. **Disagreements are
advisory** — they are reported, never corrected, and never make an input
unusable, because what to do about them is a curation decision for whoever
maintains the database.

## Finding an existing structure instead of predicting one

Paper section 2.4 describes an experimental-first hierarchy: use a solved
structure where one exists, a predicted one where it does not, and a homology
model as the last resort. Run it over a prepared run directory:

```sh
python -m ln3d_pipeline.retrieve <run_dir>          # on a LOGIN node
```

The hierarchy is RCSB PDB (via PDBe SIFTS), then the AlphaFold Protein
Structure Database, then the SWISS-MODEL Repository — all public web APIs, so
nothing is installed and nothing is licensed. **It must run where there is
internet**, which is the same constraint that puts MSA precompute on a login
node.

Work is per distinct target, keyed on UniProt accession. It writes
`<run_dir>/structures/<Target ID>.cif` and a manifest at
`<run_dir>/structures.csv` carrying, for each target: which service, which
entry, the experimental method, the resolution or model confidence, and
`query_coverage` — how much of *your* sequence the structure actually
contains. Re-running resumes from the cache; `--structure-dir` points several
runs at one shared cache.

**Read `query_coverage` before using a retrieved structure.** Asking a
service for an accession returns a structure of that protein, which is not
the same as a structure of the sequence you asked about. Measured against the
example database: ABL1 (P00519) is 1130 residues and its best solved
structure spans residues 6–512, so a retrieved structure covers **44.9%** of
the target. Nothing is discarded on that basis — whether 44.9% is usable
depends on whether the binding site is among the residues present, which the
pipeline cannot know — but the number is recorded so the decision is made
with it in hand.

`query_source` says which sequence that coverage was measured against:
`input` when the run declares a `Target Sequence`, which is the sequence it
will actually model, and `uniprot` when it does not and the canonical entry
for the accession was used instead. The second is a weaker claim — it answers
"does this structure cover the whole protein?" rather than "does it cover the
construct we are modelling?" — so the two are never reported as the same
thing. Where UniProt knows nothing of the accession either, `query_match` is
`unchecked` and the structure is still retrieved.

`--no-download` resolves and records without fetching coordinates, for
answering "how many of our targets have a solved structure at all?" without
pulling gigabytes from a public archive.

### Surveying a dataset before committing to a run

The same question, asked of a dataset you have not run yet:

```sh
ln3dp-check mydata.csv --structures                      # on a LOGIN node
ln3dp-check mydata.csv --structures --structure-sample 200
```

It reports how many targets already have a structure, which tier each came
from, and — separately — **how much of each target that structure covers**.
The two are easy to conflate and a dataset can be 99% resolved while still
being mostly fragments, so they are never reported as one number. Nothing is
downloaded, nothing is written, and a target with no structure is not a
problem: it simply gets predicted.

It surveys the targets that would *actually be modelled*, after filtering, so
the answer describes the run you would get rather than the file you have.
`--structure-sample N` surveys a deterministic subset, which is what you want
on a large dataset — the same input gives the same answer twice.

**On rate limits.** UniProt answers a burst of concurrent requests with
`429 Retry-After: 60`, and on a shared login node that limit is per *cluster
IP*, not per user — the quota being spent belongs to everyone. Canonical
sequences are therefore fetched in batches of 100, turning a 2,790-target
survey from 2,790 requests into 28, and `Retry-After` is honoured when a
service states one.

Optional connectors install as extras:

| Extra | Installs | For |
|---|---|---|
| `mysql` | SQLAlchemy, PyMySQL | reading a database directly |
| `validation` | PoseBusters, DockQ, PRODIGY | structure quality assessment (§2.10) |
| `antibody` | HADDOCK3 | antibody–antigen docking (§2.9) |

```sh
pip install 'ln3d-pipeline[all]'
```

### How each tool is reached

Not every tool can share this project's environment, and the reasons differ.
`ln3dp-doctor` tags each one with how it is reached, and prints the command
to set it up:

| Mode | Isolates | Tools |
|---|---|---|
| in-process | nothing — shares our interpreter | Boltz-2, PoseBusters, DockQ, PRODIGY |
| `[venv]` | Python packages | **HADDOCK3** |
| `[container]` | OS libraries **and the interpreter** | **proABC-2** |

**HADDOCK3 needs its own virtualenv** because it requires numpy ≥ 2, while
Boltz-2 here runs on 1.26 and DockQ pins numpy < 2. Same interpreter,
incompatible packages — so `pip install 'ln3d-pipeline[antibody]'` goes into a
*separate* venv, never the one running Boltz.

**proABC-2 cannot use a virtualenv at all.** It pins TensorFlow 1.14 and
Python 3.7; this cluster has no Python 3.7, so there is no interpreter to
build a venv around. Its published container is the only route, and it must be
pulled on a login node since compute nodes have no internet.

This is the same arrangement every workflow system of this kind uses —
Nextflow declares a container per process, Snakemake an environment per rule —
and it is why `ln3d_pipeline` itself depends only on pandas, pyyaml, numpy,
requests and openpyxl. The orchestrator stays light; the tools stay apart.

One consequence worth knowing if you extend this: a subprocess that inherits
`PYTHONPATH` or `VIRTUAL_ENV` finds our packages first, which silently undoes
the isolation. Every call into another environment goes through a helper that
scrubs those first.

## Choosing a prediction backend

Most rows need no choice: the ligand type picks the backend, as it always
has. Small molecules and nucleic acids go to Boltz-2, antibodies to HADDOCK3.

Proteins are the exception, and it is deliberate. A protein target or a
protein–protein complex can be modelled by **either Boltz-2 or AlphaFold2**,
and which one is a scientific decision rather than a property of the data —
someone reproducing earlier AlphaFold2 work, or comparing the two, needs to
be able to say so. An optional `Prediction Backend` column does that, per
row:

| `Ligand Type` | Left empty | `boltz` | `alphafold2` | `haddock3` |
|---|---|---|---|---|
| `small_molecule` | Boltz-2 | ✅ | ❌ no ligand pathway | ❌ |
| `protein` | Boltz-2 | ✅ | ✅ | ❌ |
| `antibody` | HADDOCK3 | ❌ | ❌ | ✅ |
| `dna` / `rna` | Boltz-2 | ✅ | ❌ no nucleic-acid pathway | ❌ |

**AlphaFold2 models proteins and nothing else** — there is no small-molecule
pathway and no binding affinity. Asking for it on a small-molecule row is
impossible rather than merely unwise, so `ln3dp-check` refuses it up front
with the reason, instead of the run failing inside a farm job hours later.
Rows that leave the column empty behave exactly as they did before the
column existed.

AlphaFold2 needs its own virtualenv, and not by preference: installed from
the Alliance wheelhouse it resolves to numpy 2.4.2 and scipy 1.17.1, while
Boltz-2 here runs on numpy 1.26.4 and scipy 1.13.1 — the same major-version
conflict that gives HADDOCK3 its own venv. `ln3dp-doctor` prints the exact
setup commands.

**Install `alphafold_colabfold`, not `alphafold`.** DeepMind's distribution
cannot be installed on this cluster at all: the wheel is in the Alliance
wheelhouse, but none of its pinned dependencies are available for Python 3.11
— `dm-tree 0.1.6` ships only cp37 and cp310 builds, and `tensorflow 2.11.0`
and `scipy 1.7.0` are absent entirely. `alphafold_colabfold` 2.3.4 is the
same network and the same CC BY 4.0 weights with ColabFold's data pipeline
and unpinned dependencies, and it is the variant built for precomputed MSAs,
which is this pipeline's default mode. One compatibility shim is needed:
biopython 1.80 removed `Bio.Data.SCOPData`, whose only use in AlphaFold2 is
a single residue dictionary that still exists in `Bio.Data.PDBData`, so it
is aliased before `alphafold.data.pipeline` is imported.

### MSAs: reuse or native

Stock AlphaFold2 builds its own alignments with jackhmmer and HHblits against
UniRef90, MGnify and BFD — roughly **1–6 CPU-hours per sequence**, which is
why ColabFold exists. This pipeline already computes MSAs for Boltz-2 and
caches them by sequence hash, so by default AlphaFold2 is handed those
instead and no sequence database is read at all.

That default is far cheaper, but the reason to prefer it is scientific:
feeding both backends the **same** alignment isolates the model as the
variable, which is what makes an AlphaFold2-against-Boltz-2 comparison mean
anything. The native pipeline stays available for anyone who needs stock
AlphaFold2 behaviour, and the mode used is recorded per case so the two can
never be confused in a results table.

The format conversion is lossless, which was verified rather than assumed:
a3m encodes insertions relative to the query as **lowercase letters**, and
AlphaFold2 derives its deletion matrix from that casing. Flattening it would
produce a valid a3m that AlphaFold2 reads happily and folds slightly worse,
with nothing in any log to say so.

**Multimers are paired, not merely concatenated.** AlphaFold2-multimer pairs
each chain's alignment by species, so handing it two independent alignments
produces a structure it reports no complaint about and predicts the interface
worse. The cache stores ColabFold's numeric taxonomy pairing keys rather than
UniProt-style headers, which is why the conversion keeps them: `paired_a3m()`
rebuilds ColabFold's combined multimer format from them — a `#len1,len2`
header, the concatenated queries, the rows whose key appears in every chain
paired in order, then each chain's remaining rows gap-padded as unpaired.

This was checked against a real two-chain cache rather than assumed: 6,077
keys are shared across both chains and all 6,077 appear as paired rows in the
output, which a real AlphaFold2 install then read back with the pairing
intact. A case whose chains share no keys still folds — it simply falls back
to the unpaired block, which is what stock AlphaFold2 would also do.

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

Try it against the bundled examples first -- twelve rows covering every
ligand type, with no DrugBank data in them:

```sh
bin/submit_pipeline.sh examples/mini_databases/example_database.csv --label first-run
```

Then your own database:

```sh
bin/submit_pipeline.sh path/to/database.xlsx --label my-run [--max-rounds 4]
```

The database may be `.csv`, `.tsv`, `.json`, `.xml`, `.xlsx` or `.xlsm`, or
a connection string such as `mysql+pymysql://user@host/dbname` given together
with `--sql-query` (see [Reading from a database](#reading-from-a-database)).
Headings are matched ignoring case, spaces, underscores and hyphens, so
`Ligand ID`, `ligand_id` and `LIGAND-ID` are the same column, and the
DrugBank-era headings (`DrugBank ID`, `Drug SMILES`, `UniProt ID`,
`Protein Sequence`) are still accepted. Columns the schema does not
recognise are carried through to the results as source metadata.

### Input schema

Three columns are always required:

| Column | Meaning |
|---|---|
| `Ligand ID` | Identifier for the ligand, unique within your database |
| `Target ID` | Identifier for the target |
| `Target Sequence` | The target's sequence, one letter per residue |

Plus **one representation of the ligand**, which depends on its type:

| `Ligand Type` | Give at least one of |
|---|---|
| `small_molecule` | `Ligand SMILES`, `Ligand CCD`, `Ligand InChI` |
| `protein`, `antibody`, `dna`, `rna` | `Ligand Sequence` |

Everything else is optional: `Ligand Name`, `Ligand InChIKey`,
`Ligand Molecular Weight`, `Ligand Molecular Formula`. `Ligand Type` is
itself optional and inferred from whichever representation a row carries --
**except antibodies, which must be declared**, because an antibody and an
ordinary protein drug are indistinguishable by inspection and route to
different tools.

`Ligand ID` and `Target ID` may contain only letters, digits, `.` and `-`.
Every case is written to disk as `<n>_<ligand>_<target>.yaml`, so an
underscore inside an identifier would make that filename impossible to read
back. [`examples/README.md`](examples/README.md) documents every column in
full, with a worked example in each supported format.

### Reading from a database

A ligand/target database can be read directly rather than exported first:

```sh
export LN3DP_DB_PASSWORD_FILE=~/.ln3dp-db-password    # chmod 600
bin/submit_pipeline.sh mysql+pymysql://curator@db.example.org/drugbank \
    --sql-query examples/sql/extract_drugbank.sql --label my-run
```

This needs the optional extra, `pip install 'ln3d-pipeline[mysql]'` (on an
Alliance cluster, `pip install --no-index SQLAlchemy PyMySQL`). Any engine
SQLAlchemy supports works; MySQL is simply the one the paper describes.

**Never put the password in the connection string.** On a shared machine a
command line is readable by every other user through `ps`, and your shell
records it besides. Supply it through `LN3DP_DB_PASSWORD`, or
`LN3DP_DB_PASSWORD_FILE` pointing at a file only you can read -- the pipeline
refuses a password file that others can read.

A database goes through exactly the same canonicalisation and validation as a
file, so a bad identifier or a missing column is caught the same way.

Prints `{"run_id", "run_dir", "round_1_job_ids", "state_file"}` and returns
immediately (after a short, blocking filtering stage) -- everything else
runs unattended via chained SLURM job dependencies. Check progress with:

```sh
bin/query_run_status.sh <run_id>
```

Once terminal (`DONE`, `DONE_WITH_FAILURES`, or `MAX_ROUNDS_REACHED`), results
are under `<run_dir>/consolidated/`: `final_results.csv` (every input row,
joined with the backend's result columns), `structures/` (one file per
successfully predicted pair, `.cif` from Boltz-2 or `.pdb` from HADDOCK3 --
the extension is preserved, and `final_results.csv` names the format in its
`structure_format` column), and `qa_report.csv` (one row per input pair with a
`status` explaining what happened to it -- `SUCCESS`,
`PERMANENT_FAIL_BAD_INPUT`, `PERMANENT_FAIL_OOM`,
`PERMANENT_FAIL_MAX_ROUNDS`, `FILTERED_OUT`, or `FAILED_MSA_PRECOMPUTE`).

`consolidated/sdf/` holds one multi-conformer SDF per unique small-molecule
ligand, written by Stage A rather than by the prediction itself: ten
ETKDGv3 conformers, each MMFF94-minimised, carrying its energy as an SDF
property. `conformers.csv` accounts for every ligand, including the ones
that could not be embedded or MMFF-typed. Set `GENERATE_CONFORMERS = False`
in `ln3d_pipeline/config/cluster_settings.py`, or pass `--no-conformers` to
Stage A, to skip it.

To upload newly-generated structures to a public server, once a private
API key is provided:

```sh
sbatch slurm/stage_e_upload.sh --run-dir <run_dir> --uploader rest
```

(defaults to `--uploader dryrun`, which writes what it would have uploaded
to `<run_dir>/would_upload.csv` without contacting anything).

## Assessing the structures

Structure quality assessment (§2.10) runs as a separate stage, after
consolidation and against the structures already on disk. It needs no GPU, no
Slurm allocation and no network, so it is cheap to re-run:

```sh
python -m ln3d_pipeline.validate --run-dir <run_dir>
python -m ln3d_pipeline.validate --run-dir <run_dir> --reference-dir refs/
```

Three tools, each routed by `Ligand Type`, writing one row per structure to
`consolidated/validation.csv`:

| Tool | Reports | Applies to | Needs a reference? |
|---|---|---|---|
| **PoseBusters** | pose physical validity — geometry, stereochemistry, ring planarity, internal clashes | small molecules | no |
| **PRODIGY** | predicted binding free energy and *K*<sub>d</sub> | protein, antibody | no |
| **DockQ** | interface quality and CAPRI class | all macromolecular | **yes** |

That routing is not cosmetic: PRODIGY models protein–protein interfaces and
raises when handed a one-residue small-molecule chain, so it is never offered
one. DockQ compares against an experimental counterpart — supply
`--reference-dir` holding `<Ligand ID>_<Target ID>.cif` or `.pdb`; structures
without one record that and the stage carries on.

Every structure gets a row whether or not anything ran, and a tool that
declines (DockQ with no reference) is recorded separately from one that
failed, so a column of blanks is never mistaken for a column of measurements.
Install with `pip install 'ln3d-pipeline[validation]'`; `ln3dp-doctor` reports
which are present.

## How a run works

1. **Stage A** (`ln3d_pipeline/generate_yamls.py`) -- reads the input
   database into the canonical `<run_dir>/input.csv`
   (`ln3d_pipeline/parsers.py`), filters it
   (`ln3d_pipeline/filtering.py`: reject sequences containing `.`,
   over-length sequences, RDKit-unparseable SMILES, and pairs already
   settled in `run_ledger.csv`) and generates Boltz-2 YAMLs via
   `ln3d_pipeline.framework.yaml_generator`. It also writes a free-ligand
   conformer ensemble per unique small-molecule ligand
   (`ln3d_pipeline/conformers.py`: ETKDGv3 embedding, MMFF94 minimisation),
   which is CPU-only and needs no GPU.
2. MSA precompute + patch (`ln3d_pipeline.framework.precompute_msas`,
   `patch_msa_references`) run from the login node, since compute nodes
   have no internet access. **Structure retrieval**
   (`ln3d_pipeline/retrieve.py`) runs here too, for the same reason — see
   below.
3. **Stage B** (`ln3d_pipeline/prepare_farm.py`) builds and submits a
   META-Farm batch-mode farm for round 1, excluding any protein whose MSA
   failed to precompute (`msa_excluded_subdirs.csv`).
4. **Stage C** (`ln3d_pipeline/orchestrate.py`) runs once round 1's
   farm finishes: classifies every case via
   `ln3d_pipeline.framework.farm_status` +
   `ln3d_pipeline/config/retry_policy.py`, and either submits Stage D or builds and submits the next retry round --
   self-chaining via `sbatch --dependency=afterany:...` up to
   `--max-rounds` times.
5. **Stage D** (`ln3d_pipeline/consolidate_and_qa.py`) merges every
   round's results, collects predicted structures, writes `final_results.csv` and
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
ln3d_pipeline/            filtering, schema, conformers, run_ledger, Stage A-D drivers, uploader/
ln3d_pipeline/config/     cluster_settings.py (the one file to edit for a
                          different account/resources/paths), retry_policy.py
ln3d_pipeline/framework/  vendored Boltz-2 YAML generation + META-Farm layer
slurm/                    sbatch templates for stages A/C/D/E
bin/                      submit_pipeline.sh, query_run_status.sh
external_trigger/         contract + stub client for the future DrugBank-watcher server
examples/                 mini databases in four formats + the SQL extraction template
scripts/                  migrate_legacy_run.py, cleanup_boltz_cache.py
docs/                     environment.md, framework.md
tests/                    parsers, schema, MSA, consolidation, Stage A-D smoke test
```

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for environment set-up, how to run
the tests, the commit conventions this repository follows, and which changes
need checking against a real cluster run before they can be merged.

Development happens on
[Bitbucket](https://bitbucket.org/wishartlab/ligand-in-3d-pipeline); the
[GitHub repository](https://github.com/salian97/ligand-in-3d-pipeline) is a
read-only mirror carrying `main` and release tags.

## Licence

MIT -- see [`LICENSE`](LICENSE). You may use, modify and redistribute this
code, including commercially, provided the copyright notice and licence text
are preserved.

**The licence covers this source code only.** Data you run through the
pipeline carries its own terms, which are yours to observe: DrugBank, for
instance, is licensed CC BY-NC for academic use, and nothing in this
repository grants any right to it. The example databases under `examples/`
are a deliberate exception -- every sequence and structure in them came from
a public-domain or CC BY source, documented row by row in
[`examples/README.md`](examples/README.md), so they can be redistributed
freely with the pipeline.

## Citing this work

If this pipeline contributes to published work, please cite it. GitHub
renders a citation box from [`CITATION.cff`](CITATION.cff), which is also
what Zenodo reads when minting a DOI for a release.

A manuscript describing the pipeline is in preparation for *Journal of
Cheminformatics*; this section will name it once it is published.
