# Ligand-in-3D Pipeline (Ln3DP)

[![tests](https://github.com/salian97/ligand-in-3d-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/salian97/ligand-in-3d-pipeline/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Automated structure and binding-affinity prediction for ligand-target
complexes at database scale, with Boltz-2, AlphaFold2 and HADDOCK3 -- on
Digital Research Alliance of Canada clusters, on any other Slurm cluster, or
on one workstation with no scheduler at all. Supply a ligand/target database
as CSV, TSV, JSON, XML or Excel, or read one straight out of MySQL, with at
least `Ligand ID`, `Target ID` and `Target Sequence` columns; the pipeline
reads whichever format it is into one canonical table
(`ln3d_pipeline/parsers.py`), filters it, sends each pair to a predictor,
writes that predictor's inputs, runs them -- through META-Farm, a plain
Slurm job array, or a pool of workers on one machine -- retries
reason-code-classified failures automatically (bounded by a round cap), and
produces a consolidated results CSV, an organized structure directory, and a
QA report -- without further manual intervention.

Five classes of complex are modelled -- small-molecule, protein-protein,
antibody, protein-DNA and protein-RNA. Boltz-2 is the default for all five.
A paired antibody whose epitope is known is docked with HADDOCK3 instead,
guided by paratope restraints from ProABC-2 when the row does not supply
them, and a protein target or protein-protein complex can be sent to
AlphaFold2 by choice, per row (see
[Choosing a prediction backend](#choosing-a-prediction-backend)). Binding
affinity is predicted for small-molecule ligands only, because a Boltz-2
affinity binder must be a `ligand` chain.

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
- routing five classes of complex to Boltz-2, AlphaFold2 or HADDOCK3
  docking, and writing that predictor's inputs
- unattended execution through META-Farm or plain Slurm arrays on a
  cluster, or a pool of workers on a workstation, with reason-coded retries,
  consolidation and a QA report -- the same results whichever runs it (see
  [Where the cases run](#where-the-cases-run))

**It does not install the tools it drives.** Boltz-2, AlphaFold2, HADDOCK3
with ProABC-2, and the validation tools (PoseBusters, DockQ, PRODIGY) are
each installed and licensed separately by whoever runs the pipeline, which
then runs them from wherever they are installed (see
[How each tool is reached](#how-each-tool-is-reached)); `ln3dp-doctor` says
which are present. Existing structures are fetched from RCSB PDB, the
AlphaFold Protein Structure Database and the SWISS-MODEL Repository over
their public APIs (see
[Finding an existing structure](#finding-an-existing-structure-instead-of-predicting-one)).
The other tools the paper uses -- AlphaFold3, trRosettaRNA/SimRNA and
AutoDock Vina -- are not driven by the pipeline at all: where one is used,
it runs outside this pipeline and its output is supplied back as an
ordinary input, through the same canonical schema as everything else.
AlphaFold3 in particular requires a licence from Google DeepMind.

That boundary is deliberate: it keeps the orchestration layer independent
of any single predictor's installation, licensing and hardware demands.
`docs/environment.md` covers the Boltz-2 install this project was built and
validated against.

To set a new deployment up:

```sh
python -m ln3d_pipeline.initialize    # always works from a checkout
ln3dp-init                            # short form, after `pip install -e .`
```

It detects the scheduler, the module system and META-Farm, asks for the
account to charge, the address for job notifications and where runs should
live, warns if that filesystem is close to its file quota, and writes
`~/.config/ln3dp/config.toml`. On a machine with no Slurm it does not ask
for an account or an address, since nothing would use them, and with no
module system it writes `modules = []` so that no stage tries `module load`. It offers to build the virtualenv and
install the optional extras, showing the commands first and doing nothing
without agreement. It ends by running the check below.

Every setting can also be given as an environment variable, which
overrides the file — see `docs/environment.md` for the full table and the
precedence.

To see what is usable on your machine and what is missing:

```sh
python -m ln3d_pipeline.doctor    # always works from a checkout
ln3dp-doctor                      # short form, after `pip install -e . --no-deps`
```

It reports every core requirement, every connector and every optional
feature, with the exact command to install anything absent -- a `module
load` and wheelhouse recipe on a cluster, a virtualenv and PyPI one
elsewhere -- and which executor a run here would use. It also lists
every setting and where its value came from — a config file, an environment
variable, or the committed default — and says loudly which ones have never
been set here, since a value nobody chose is the failure that costs a whole
run. `--strict` exits non-zero when something required is missing or a
committed placeholder is still in use, for use in a job script.

To see what *your input file* would do, without running anything:

```sh
python -m ln3d_pipeline.check my_pairs.xlsx    # always works from a checkout
ln3dp-check my_pairs.xlsx                      # short form, after `pip install -e .`
ln3dp-check 'mysql+pymysql://user@host/db' --sql-query extract.sql
```

It reports how many pairs would be modelled, how many would be dropped and
why (with example identifiers), which backend each ligand type routes to,
where this machine's alignments would come from, and the sequence-length
distribution that drives cost. It writes nothing and takes seconds, so an
unfamiliar database can be checked before a run is started rather than after
one has failed. Exits 0 if at least one pair would be modelled, 1 otherwise. `--ignore-ledger` counts pairs already settled in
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

### Structures for docking

Retrieval above answers "does a structure exist for this target?". A docking
case asks something stricter: **both** partners need coordinates, and
whatever is missing has to be produced before docking can start. That runs as
its own step, on a login node, between Stage A and MSA precompute:

```sh
python -m ln3d_pipeline.structure_provision --run-dir <run_dir>   # LOGIN node
```

`bin/submit_pipeline.sh` already does this, and it is a no-op unless some row
routes to a docking backend.

**Both halves of that slot are forced rather than chosen.** Retrieval needs
the internet and Stage A runs under `sbatch` on a compute node, which has
none. And the folding cases this step writes need MSAs, which precompute
builds next — writing them any later would leave them with no alignment and
no way to build one.

It resolves what the input supplies and what the hierarchy can retrieve, then
writes one ligand-free Boltz-2 case per remaining **unique sequence**. That
last word is what makes the whole arrangement work: an unbound structure
depends on one sequence, not on a pair, so a panel of fifty antibodies
against one antigen folds that antigen once. Those cases go into the ordinary
Boltz-2 farm, and the HADDOCK3 farm is submitted with a Slurm dependency on
it — folding is GPU work, docking is CPU work, and neither farm can do the
other's job.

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
| `[venv]` | Python packages | **HADDOCK3**, **AlphaFold2**, **proABC-2** |

**HADDOCK3 needs its own virtualenv** because it requires numpy ≥ 2, while
Boltz-2 here runs on 1.26 and DockQ pins numpy < 2. Same interpreter,
incompatible packages — so `pip install 'ln3d-pipeline[antibody]'` goes into a
*separate* venv, never the one running Boltz.

**AlphaFold2 needs its own virtualenv** because jaxlib ships its own CUDA 12
runtime and cannot share an interpreter with Boltz-2's torch. It takes two
installs, both required — see
[Choosing a prediction backend](#choosing-a-prediction-backend).

**proABC-2 needs its own virtualenv** for an ordinary reason: it caps pandas
below 3, and this project runs pandas 3. Version 1.0.1 runs on Python
3.10–3.13 with no TensorFlow. Install it from git rather than PyPI, which
still serves 0.1.2 — the old TensorFlow 1.14 / Python 3.7 release that could
only run from a container. It also needs HMMER and IgBLAST; IgBLAST has no
module on this cluster, so stage NCBI's release tarball from a login node,
since compute nodes have no internet. `ln3dp-doctor` prints the exact
commands.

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
has. Small molecules and nucleic acids go to Boltz-2, paired antibodies to
HADDOCK3.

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
| `antibody`, paired, epitope known | HADDOCK3 | ✅ | ❌ | ✅ |
| `antibody`, paired, no epitope | Boltz-2 | ✅ | ❌ | ✅ |
| `antibody`, single-domain | Boltz-2 | ✅ | ❌ | ✅ |
| `dna` / `rna` | Boltz-2 | ✅ | ❌ no nucleic-acid pathway | ❌ |

**An antibody goes to HADDOCK3 only when the row knows where the interface
is.** HADDOCK3 is *information-driven* docking, and almost all of its
advantage is bought with epitope knowledge. On the same 82 SAbDab complexes
(Giulini et al., *Bioinformatics* 2024), a true paratope and epitope give
0.66 top-1 and 0.92 top-10; a vague epitope gives 0.28/0.60; and with no
epitope at all — BonvinLab's "All Surface" scenario — it collapses to **0.075
top-1**. Modern co-folding reaches roughly 0.38 at a single seed. So a row
that cannot say where the antigen is contacted goes to Boltz-2: HADDOCK3
would be about five times worse, and HADDOCK's own developers advise
preferring AlphaFold-type methods when no epitope is known.

Supply the epitope with the optional `Epitope Residues` column (and the
paratope with `Paratope Residues`); both take selections like
`31-35,50,52-56`. Filling `Epitope Residues` is what moves a paired antibody
onto the docking route.

**Single-domain antibodies go to Boltz-2 either way.** Camelid VHH,
nanobodies, VNAR and human dAbs have no light chain, and the split is made on
exactly that — the chain count in `Ligand Sequence`, where `|` separates
chains — rather than on any attempt to recognise a VHH. The reason is
concrete: ProABC-2, which supplies HADDOCK3's paratope restraints, requires a
light-chain FASTA, so every single-domain class fails there in the same way.
A sequence-hallmark test would be worse: the Kabat 37/44/45/47 tetrad leaks in
both directions, and a humanised VHH loses the signature by construction,
which is why OPIG uses a random forest for it rather than a rule.

It is *not* that single-domain antibodies are easier to co-fold — they are
harder, with AlphaFold3 scoring 38.1% on conventional antibodies against
31.4% on nanobodies. The decision rests on HADDOCK3 being weak in the regime
this pipeline actually runs it: with no known epitope, BonvinLab's own
"All Surface" scenario scores 7.5% top-1 against AlphaFold-type methods'
32.5% on the same complexes, and HADDOCK's developers advise preferring the
latter when no epitope is available. `ln3dp-check` reports the split, so a
row that went somewhere unexpected explains itself — including single-domain
rows that name an epitope the run will not use, since Boltz-2 takes no
restraints and silently discarding supplied information would be worse.

**AlphaFold2 models proteins and nothing else** — there is no small-molecule
pathway and no binding affinity. Asking for it on a small-molecule row is
impossible rather than merely unwise, so `ln3dp-check` refuses it up front
with the reason, instead of the run failing inside a farm job hours later.
Rows that leave the column empty behave exactly as they did before the
column existed.

AlphaFold2 needs its own virtualenv, and not by preference: jaxlib ships its
own CUDA 12 runtime and cannot share an interpreter with Boltz-2's torch.
`ln3dp-doctor` prints the exact setup commands, and there are **two** of them.

**Install `alphafold_colabfold`, not `alphafold`.** DeepMind's distribution
cannot be installed on this cluster at all: the wheel is in the Alliance
wheelhouse, but none of its pinned dependencies are available for Python 3.11
— `dm-tree 0.1.6` ships only cp37 and cp310 builds, and `tensorflow 2.11.0`
and `scipy 1.7.0` are absent entirely. `alphafold_colabfold` 2.3.4 is the
same network and the same CC BY 4.0 weights with ColabFold's data pipeline,
and it is the variant built for precomputed MSAs, which is this pipeline's
default mode.

**Then pin the stack, or complexes will fail and single chains will not.**
Installed plainly it resolves to numpy 2.4.2 and jax 0.10.2, and in that
combination AlphaFold2's monomer path works while every multimer raises
inside `msa_pairing.py` — numpy 2.0 removed `np.string_` and stopped
accepting `np.sum(generator)`. A farm built on the default install would
fold single chains happily for hours and fail every protein–protein case.
jax 0.10 in turn *requires* numpy ≥ 2, so the working combination is a
matched older set: `numpy<2`, `jax==0.4.28`,
`jaxlib==0.4.28+cuda12.cudnn89`, `dm_haiku==0.0.11`.

One compatibility shim remains: biopython 1.80 removed `Bio.Data.SCOPData`,
whose only use in AlphaFold2 is a single residue dictionary that still exists
in `Bio.Data.PDBData`, so it is aliased before `alphafold.data` is imported.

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

**Multimers are paired, and AlphaFold2 does the pairing.** AlphaFold2-multimer
infers which chains touch by seeing how their alignments co-vary *within* an
organism. Hand it two independent alignments and it still returns a confident
structure, built without the one signal that makes multimer prediction work.

Our cache has no organisms in it: ColabFold stores a numeric pairing key per
row instead — a dense index, `-1` meaning "pairs with nothing", and emphatically
not an NCBI taxon id despite looking like one. The obvious move is to pair the
rows ourselves and hand over a pre-paired alignment. This pipeline does the
opposite: it renders each key **as a species identifier** in the row's
description, which is exactly where AlphaFold2's `msa_pairing` looks, and lets
AlphaFold2's own tested code do the pairing. Each key occurs at most once per
chain, so each synthetic species holds one row per chain and the pairing comes
out identical to ColabFold's.

The reason for preferring that is narrow and worth stating: a mistake in our
own pairing would not crash, it would return a slightly worse structure with
nothing in any log. Keeping our code out of that path is the point.

Checked three ways rather than assumed — against a real two-chain cache
(6,077 shared keys, every one encoding to a distinct species), against a
synthetic two-chain case run through AlphaFold2's real `pair_and_merge`, and
by asking the installed AlphaFold2's own `msa_identifiers` to read the keys
back. A key too large for AlphaFold2's five-character species field is
refused rather than truncated, because truncating would silently merge two
organisms and pair the wrong rows.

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

### Where the cases run

Which tool runs a case follows from the input (see
[Choosing a prediction backend](#choosing-a-prediction-backend)). *How* the
cases are fanned out is a separate choice, the **executor**:

| Executor | Runs a farm as | Where |
|---|---|---|
| `metafarm` | META-Farm's `submit.run`: a Slurm array whose jobs balance the cases between them | Alliance clusters |
| `slurm` | a plain `sbatch --array`, up to 998 tasks; above that each task runs several batches in turn | any Slurm cluster |
| `local` | a pool of workers on this machine, one per visible GPU | a workstation, or an interactive allocation |
| `parallel` | the same pool, run by GNU Parallel (or `xargs -P`) | a Linux machine with no scheduler |

`auto`, the default, takes the first of `metafarm`, `slurm` and `local` that
works here; `parallel` runs only when named. Choose one with
`--executor NAME` on `bin/submit_pipeline.sh`, `LN3DP_EXECUTOR`, or
`executor = "..."` in the config file, and `ln3dp-doctor` shows which a run
would use. A run records the executor it started with and its retry rounds
use the same one, whatever the setting says by then.

The answer does not depend on the choice: `tests/test_executor_equivalence.py`
runs one input -- with a retry, a batch that runs out of rounds, a case
skipped inside a good batch and a filtered row -- through every executor
that can run without a cluster, and requires byte-identical
`final_results.csv` and `qa_report.csv`.

With `local` or `parallel` there is nothing to submit to, so
`bin/submit_pipeline.sh` runs every stage itself and **stays in the
foreground until the QA report is written** -- start it under `nohup` or
`tmux` for anything long. Workers are pinned to one GPU each through
`CUDA_VISIBLE_DEVICES`. A Boltz-2 or AlphaFold2 farm on a machine with no
visible GPU is refused before anything runs; both need CUDA, so on a Mac
`local` is for preparing and checking inputs, not for folding them. The
knobs -- `MAX_FARM_JOBS` and `ARRAY_CONCURRENCY` for `slurm`,
`LOCAL_WORKERS` and `LOCAL_GPUS` for the pool -- are in
[`docs/environment.md`](docs/environment.md#how-cases-are-run).

### Large runs: where the structures go

By default each predicted structure is written as its own file, which is the
clearest thing to do and is fine up to a few tens of thousands of cases.

Past that, the limit you hit is not disk space — it is the **number of
files** your filesystem allows. `/scratch` on an Alliance cluster permits a
million; a 400,000-case run needs roughly 1.6 million. The run does not fail
at submission. It fails partway through, on file creation, with most of its
compute already spent. `ln3dp-estimate` tells you the case number at which
that would happen.

```sh
bin/submit_pipeline.sh big_database.csv --label big-run \
    --output-format sqlite --materialize-inputs
```

Those two flags address the two halves of the same problem, and a large run
wants both.

**`--output-format sqlite`** puts predicted structures into
`consolidated/structures.sqlite` rather than one file each in
`consolidated/structures/`. On a 500-case measurement that is 1,004 files
becoming 4, and 1.38 MB becoming 0.17 MB, at about half a millisecond per
structure.

**`--materialize-inputs`** stops Stage A writing every case's YAML up front.
It records the plan in `case_manifest.csv` instead, and each batch rebuilds
its own inputs in `$SLURM_TMPDIR` immediately before running. Node-local
storage is not on the shared filesystem, so those rebuilt copies never count
against its quota at all — not "created and then deleted", never counted.
Nothing is lost if a job dies, because the manifest can rebuild any batch at
any time.

It also removes a stage. Stage A normally generates before any MSA exists,
which is why `patch_msa_references` has to go back over every file
afterwards; building at run time means the cache is already there and the
right path is written the first time.

The MSA cache is packed the same way — into `msa_cache.sqlite` rather than
one `<msa_key>.csv` per distinct sequence — and each batch extracts only the
handful it needs. That happens automatically with `--materialize-inputs`,
and *only* with it: without materialisation the YAMLs on disk are patched to
point at loose files, so packing them away would leave every case pointing
at a path that is not there, and boltz would run it with no alignment rather
than fail.

`sqlite` rather than `zip` because a farm job can be killed by walltime at
any moment: SQLite commits each structure atomically, while a zip
interrupted mid-append can lose the central directory that describes its
contents — and with it the whole archive rather than the one entry. `zip`
and `files` are both available if you want them.

Getting structures back out:

```sh
ln3dp-extract --run-dir <RUN_DIR> --pair DB00001 P00734 --out ./
ln3dp-extract --run-dir <RUN_DIR> --all --out ./structures/
```

Everything downstream — validation, upload, the QA report — reads through
the container, so nothing else about a run changes.

### Where alignments come from

Every protein chain needs a multiple sequence alignment, and by default the
pipeline fetches them from the **ColabFold MSA server**. That needs nothing
installed, works anywhere with internet, and is the right tool for most
datasets — the sequence-hash cache deduplicates heavily, so the DrugBank run
of 18,932 pairs needed only 2,790 alignments.

It stops being the right tool at roughly ten thousand distinct sequences.
One alignment per case against a free shared public service is abusive, and
would be rate-limited long before finishing. For that, run a local MMseqs2
search instead:

```sh
export LN3DP_MSA_PROVIDER=mmseqs2
```

`ln3dp-doctor` reports whether it is usable and what is missing. On an
Alliance cluster the ~578 GB of databases are already on CVMFS; elsewhere
they come from <https://colabfold.mmseqs.com/>, with `LN3DP_MSA_DATABASES`
pointing at them.

Selecting it changes the **shape** of a run, and `bin/submit_pipeline.sh`
handles that for you. Searching a 578 GB index wants many cores and a lot of
memory, which is exactly what the Alliance asks people to keep off a login
node — where ColabFold precompute runs, because it needs internet and almost
no CPU. So with `mmseqs2` the MSA stage becomes its own Slurm job
(`slurm/stage_msa_precompute.sh`), and **Stage B is held behind it** with
`afterok`, rather than only the farm: Stage B reads the precompute failure
log to decide which cases have no alignment, and running it early would
submit those cases to fold with no MSA at all. Nothing about this is manual —
the run is simply in the queue when the script exits, instead of partly done.

One caveat to decide for yourself: a local search **cannot pair the chains of
a complex**. It writes `.a3m`, which carries no taxonomy ids, and those are
what multimer pairing uses. For single chains the two providers are
equivalent; for a protein–protein complex they are not. `ln3dp-check` counts
how many rows in *your* input that applies to, so it is a number rather than
a caveat, and `ln3dp-doctor` reports it as `pairs_chains`.

The default, `auto`, uses the local search only when every one of its
requirements is met and the server otherwise. Naming `mmseqs2` explicitly
and finding it unusable is an error rather than a silent fall back to the
service you were trying to avoid.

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
`Ligand Molecular Weight`, `Ligand Molecular Formula`, `Ligand Structure` and
`Target Structure` (paths to coordinates you already have, which take
precedence over retrieving or folding that partner), and — for antibody
rows — `Epitope Residues` and `Paratope Residues`, which take selections like
`31-35,50,52-56`, and `Ligand Modifications` / `Target Modifications`, which
name chemically modified residues as `3:OMU` or `1-19:UPS` (see
[`examples/README.md`](examples/README.md) — they matter for nucleic-acid
drugs, which are almost never unmodified). Those two are not merely metadata: `Epitope Residues`
**changes which backend runs the row**, because HADDOCK3 is only worth using
when the interface is known. See the routing table above. `Ligand Type` is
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

Prints `{"run_id", "run_dir", "executor", "round_1_job_ids", "msa_job_id",
"stage_b_job_id", "state_file"}`. With a scheduler it returns immediately
(after a short, blocking filtering stage) and everything else runs
unattended via chained Slurm job dependencies. With `local` or `parallel` it
returns when the run is finished, and `round_1_job_ids` holds a synthetic id
naming the pool that ran round 1.

Every key is always present. Which ones carry a value says how the run was
shaped: with the ColabFold server, `round_1_job_ids` lists round 1's farm
jobs and the two job-id fields are empty, because the MSA stage already ran
on the login node. With a local MMseqs2 search it is the other way round --
round 1's farm does not exist yet, since Stage B builds it once the MSA job
finishes, so `round_1_job_ids` is empty and the farm's job ids appear in
`orchestration_state.json` from that point on. Check progress with:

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
that could not be embedded or MMFF-typed. Set `generate_conformers = false` in your config file (or
`LN3DP_GENERATE_CONFORMERS=0`), or pass `--no-conformers` to Stage A, to
skip it.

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
   below. With a local MMseqs2 search the constraint is the opposite one
   (many cores, no network), so on a cluster this step becomes its own
   Slurm job and step 3 is held behind it — see "Where alignments come
   from". With no scheduler it simply runs here.
3. **Stage B** (`ln3d_pipeline/prepare_farm.py`) builds round 1's farms --
   one per backend, excluding any protein whose MSA failed to precompute
   (`msa_excluded_subdirs.csv`) -- and hands them to the run's executor
   (`ln3d_pipeline/executors/`), which it resolves once and records in
   `orchestration_state.json`. Then it chains Stage C behind them. It
   knows their job ids, so it is the only thing that can — which is what
   lets it run as a job itself when the MSA stage did.
4. **Stage C** (`ln3d_pipeline/orchestrate.py`) runs once round 1's
   farm finishes: classifies every case via
   `ln3d_pipeline.framework.farm_status` +
   `ln3d_pipeline/config/retry_policy.py`, and either starts Stage D or
   builds the next retry round -- each failed batch retried by the backend
   it came from -- and chains itself behind it, up to `--max-rounds` times:
   with `sbatch --dependency=afterany:...` under a scheduler, in the same
   process without one.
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
ln3d_pipeline/config/     cluster_settings.py (every setting and why its
                          default is what it is), sources.py (where a value
                          comes from: flag, environment, config file,
                          committed default), retry_policy.py
ln3d_pipeline/executors/  how a farm's cases are run: metafarm, slurm,
                          local, parallel -- and the one seam they share
ln3d_pipeline/framework/  vendored Boltz-2 YAML generation + META-Farm layer
slurm/                    sbatch templates for stages A/C/D/E, plus the MSA
                          stage and Stage B for when a local search makes
                          each of them a job
bin/                      submit_pipeline.sh, query_run_status.sh
external_trigger/         contract + stub client for the future DrugBank-watcher server
examples/                 mini databases in four formats + the SQL extraction template
scripts/                  migrate_legacy_run.py, cleanup_boltz_cache.py,
                          run_tests_without_boltz.py
docs/                     environment.md, framework.md, known_issues.md,
                          test_campaign.md, mac_testing.md
tests/                    parsers, schema, MSA, consolidation, Stage A-D smoke
                          test, and a run of every executor end to end
                          (a stand-in boltz lives in tests/fixtures/)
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
