# Boltz-2 Framework

A modular, reusable Python library for generating Boltz-2 input YAML files from protein-ligand pair data, with built-in support for mass parallelization via meta-farm.

## Features

- **Modular Architecture**: Clean separation of concerns with specialized modules
- **Flexible Configuration**: JSON-based or programmatic configuration
- **CSV Input**: Read protein sequences and ligand SMILES from CSV files
- **Pilot/Regular Chunks**: Automatic pilot file generation with MSA path management
- **Meta-Farm Integration**: Generate table.dat and supporting scripts for parallelization
- **Customizable Naming**: Control file naming schemes and directory structure
- **Progress Tracking**: Built-in logging and progress reporting
- **Data Filtering**: Filter and validate input data before processing

## Quick Start

### Basic Usage

```python
from ln3d_pipeline.framework import BoltzConfig, BoltzYAMLGenerator

# Create configuration
config = BoltzConfig(
    input_csv="proteins_ligands.csv",
    output_dir="output",
    chunk_size=100,
)

# Generate YAMLs
generator = BoltzYAMLGenerator(config)
stats = (generator
         .load_data()
         .filter_data()
         .generate())

print(f"Generated {stats['total_files']} YAML files")
```

### CSV Input Format

Your CSV file should contain the following columns:
- `UniProt ID` - Protein identifier
- `Protein Sequence` - Amino acid sequence
- `DrugBank ID` - Ligand/compound identifier  
- `Drug SMILES` - SMILES string for the ligand

Column names are customizable via configuration.

### Configuration

Configuration can be created in several ways:

#### 1. Programmatically

```python
from ln3d_pipeline.framework import BoltzConfig

config = BoltzConfig(
    input_csv="data.csv",
    output_dir="output",
    chunk_size=100,
    msa_template="/cluster/output/{pilot_head}/msa/{pilot_head}_0.csv",
    verbose=True,
)
```

#### 2. From JSON File

```python
from ln3d_pipeline.framework import BoltzConfig

config = BoltzConfig.from_json("config.json")
```

The keys are `BoltzConfig`'s field names. To start from a complete file,
build a config in Python and save it with `config.to_json("config.json")`.

## Core Modules

### BoltzConfig
Configuration management for generation parameters.
- Set input/output paths
- Configure CSV column names
- Define MSA templates and file naming
- Control YAML structure options

### DataProcessor
Handles CSV data loading, filtering, and grouping.
- Load protein-ligand pairs from CSV
- Filter rows by column values
- Remove rows with missing/empty data
- Group data by protein ID

### YAMLBuilder
Constructs proper Boltz-2 YAML structures.
- Build protein entries with optional MSA paths
- Build ligand SMILES entries
- Construct complete YAML structures
- Support for properties and affinity definitions

### BoltzYAMLGenerator
Main orchestrator for YAML generation.
- Load and validate data
- Generate YAML files with proper naming
- Organize files in subdirectories
- Create subdirectory key for tracking

### MSAHandler
Manages MSA (Multiple Sequence Alignment) paths.
- Generate MSA paths for non-pilot files
- Pilot files don't include MSA (they generate it)
- Subsequent files reference pilot's MSA
- Template-based path generation

### MetaFarmIntegration
Integration with meta-farm for parallelization.
- Generate `table.dat` for meta-farm job scheduling
- Create customized `single_case.sh` scripts
- Generate `job_script.sh` and `config.h` templates

## Advanced Usage

### With MSA Templates

```python
from ln3d_pipeline.framework import BoltzConfig, BoltzYAMLGenerator

config = BoltzConfig(
    input_csv="data.csv",
    output_dir="output",
    chunk_size=100,
    # {pilot_head} is replaced with actual pilot filename
    msa_template="/cluster/storage/boltz/{pilot_head}/msa/{pilot_head}_0.csv",
    enable_msa=True,
)

generator = BoltzYAMLGenerator(config)
stats = generator.load_data().filter_data().generate()
```

### Data Filtering

```python
from ln3d_pipeline.framework import BoltzConfig, BoltzYAMLGenerator

config = BoltzConfig(input_csv="data.csv", output_dir="output")
generator = BoltzYAMLGenerator(config)

# Filter by specific proteins or other columns
generator.load_data().filter_data({
    'UniProt ID': ['P12345', 'P67890'],  # List of values
})
generator.generate()
```

### Meta-Farm Integration

```python
from ln3d_pipeline.framework import BoltzConfig, BoltzYAMLGenerator
from ln3d_pipeline.framework.meta_farm_integration import MetaFarmIntegration

# Generate YAMLs first
config = BoltzConfig(input_csv="data.csv", output_dir="output")
generator = BoltzYAMLGenerator(config)
stats = generator.load_data().filter_data().generate()

# Generate meta-farm files
MetaFarmIntegration.generate_table_dat_by_directory(
    yaml_output_dir=config.get_full_yaml_output_path(),
    output_path="boltz2_farm/table.dat",
    relative_paths=True
)

# Create scripts (customize as needed for your cluster)
MetaFarmIntegration.create_single_case_script(
    output_path="boltz2_farm/single_case.sh",
    boltz_command_template="boltz2 $YAML_FILE",
    # Optional: catch cases that exit 0 but write no structure
    output_check_pattern="boltz_results_$YAML_STEM/predictions/$YAML_STEM/*.cif",
)
```

### Handling MSAs: two modes, pick one for your cluster

Boltz requires an MSA for every protein chain — it errors out (`Missing MSA's
in input and --use_msa_server flag not set`) rather than silently falling
back to single-sequence mode. There are two ways to supply it, and the
right one depends entirely on whether **your farm's compute nodes** (not
just the login node) have internet access. Check this before choosing —
many HPC clusters (including all current Digital Research Alliance of
Canada systems) give compute nodes no internet at all, even though the
login node does.

**Mode 1 — compute nodes have internet.** Simplest option: just add
`--use_msa_server` to `boltz_command_template`. Boltz calls the MSA server
itself, live, once per job:

```python
MetaFarmIntegration.create_single_case_script(
    output_path="boltz2_farm/single_case.sh",
    boltz_command_template="boltz2 $YAML_FILE --use_msa_server",
)
```

Nothing else in this section applies — skip straight to Tracking Run
Outcomes below. (If many YAML files share the same protein against
different ligands, this recomputes that protein's MSA redundantly on every
job; the pre-existing pilot/`msa_template` mechanism in `BoltzConfig` — see
Advanced Usage above — can dedupe that if it matters at your scale, since
it also relies on a job being able to reach the MSA server.)

**Mode 2 — compute nodes have no internet** (e.g. Rorqual, Nibi, Fir,
Narval, or any similarly-configured cluster). `--use_msa_server` cannot
work inside the actual farm jobs, so every MSA has to be computed upfront,
from the login node, before the farm ever runs. Two standalone,
cluster-agnostic scripts handle this — point them at any run directory
that has a `yamls/` folder and the `subdirectory_key.csv` the generator
writes alongside it:

```bash
# 1. One MSA-server call per UNIQUE protein, not per YAML file — for a
#    combinatorial protein x ligand batch this is a large reduction
#    (e.g. 539 unique proteins for 257,623 YAML files in one real run).
#    Run this on the login node (needs internet); safe to re-run/resume,
#    since already-computed <uniprot_id>.csv files are skipped.
python -m ln3d_pipeline.framework.precompute_msas /path/to/run_dir --workers 8

# 2. Patch every YAML's protein block with msa: <path-to-that-protein's-csv>.
#    Idempotent — already-patched files are left alone, so safe to re-run
#    (e.g. after (1) finishes computing MSAs for proteins that were still
#    pending on an earlier pass).
python -m ln3d_pipeline.framework.patch_msa_references /path/to/run_dir
```

Then generate `single_case.sh` **without** `--use_msa_server` — every YAML
already carries its own `msa:` reference, so boltz loads it directly:

```python
MetaFarmIntegration.create_single_case_script(
    output_path="boltz2_farm/single_case.sh",
    boltz_command_template="boltz2 $YAML_FILE",
)
```

Both scripts are independent of any one run — they take the run directory
as a plain argument, so reusing them for a new batch is just pointing them
at the new directory. `precompute_msas.py --help` and
`patch_msa_references.py --help` document all options (worker count,
retries, a custom MSA server URL, a custom `--msa-dir`).

`patch_msa_references.py` mutates YAML files in place, so it's built to be
safe to run against a large real batch without a dry run first (though
`--dry-run` is there too, reporting `would_patch` counts without writing
anything): it only ever touches the `sequence:` line inside a `protein:`
block, never an `rna:`/`dna:` block's own `sequence:` field; every protein
chain in a case gets its own `msa:` line, so a protein-protein complex is
fully patched rather than skipped; a case is patched only when *all* of its
chains have an MSA on disk, since patching some and not others would leave a
file that looks done but still auto-generates the rest; writes are atomic
(temp file + rename), so an interruption mid-run can't leave a half-written
YAML behind; and every per-file problem is caught, logged to
`<run_dir>/msa_patch_failures.log`, and counted rather than aborting the
whole batch.

There is no `--skip-sequence-check` any more, and nothing to check: the MSA
for a chain is looked up from that chain's own sequence, so attaching the
wrong one is not expressible. For the same reason the cache is keyed by a
hash of the sequence (`msa_handler.msa_key`) rather than by target id --
Boltz requires that proteins sharing a sequence share an MSA, and a protein
ligand has no target id of its own.

**For new runs, going forward:** if you already have a populated MSA cache
(from a previous `precompute_msas.py` run, e.g. because many proteins recur
across projects) before you generate a *new* batch of YAMLs, set
`precomputed_msa_dir` on `BoltzConfig` and the generator writes `msa:`
directly at generation time — no patch step needed for those proteins:

```python
config = BoltzConfig(
    input_csv="data.csv",
    output_dir="output",
    precomputed_msa_dir="/path/to/run_dir/msa_cache",  # <uniprot_id>.csv files
)
```

This applies per-protein, not all-or-nothing: a protein whose MSA already
exists there gets `msa:` on *every* one of its files, pilot included
(unlike the `msa_template` pilot-generates/others-reference scheme above,
since here the MSA is already fully computed — there's no pilot job left
to generate it). A protein with no precomputed MSA yet is generated exactly
as before (no `msa:`, falling back to `msa_template` if set), and
`generate()`'s returned stats report `proteins_with_precomputed_msa` /
`proteins_without_precomputed_msa` so you know how many are left to run
`precompute_msas.py` + `patch_msa_references.py` for afterward. Leaving
`precomputed_msa_dir` unset (the default) keeps existing behavior exactly
as-is.

### Tracking Run Outcomes

`single_case.sh` records the outcome of every case to
`STATUSES/status.$METAJOB_ID` -- one file per concurrent worker, so two
never append to the same one. Under Slurm the worker is the array task,
`${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}`; an executor with no
scheduler sets `LN3DP_WORKER_ID` for each of its workers instead, and the
script prefers it when it is set (see `ln3d_pipeline/executors/`). The
format is the one meta-farm's own
`resubmit.run`/`Status.run` understand (`<case_id> <exit_status>`), plus a
third `<reason>` field: `OK`, `OOM`, `EXCEPTION`, `BAD_INPUT`, `NO_OUTPUT`
(exited 0 but produced no output — only checked if `output_check_pattern`
is set), or `UNKNOWN`. Each case's combined stdout/stderr is also saved to
`case.log` inside its working directory.

Once a farm has run (or partially run), summarize the outcomes with:

```bash
python -m ln3d_pipeline.framework.farm_status boltz2_farm/
python -m ln3d_pipeline.framework.farm_status boltz2_farm/ --list --failed-only
python -m ln3d_pipeline.framework.farm_status boltz2_farm/ --csv summary.csv
```

This cross-references `table.dat` against `STATUSES/status.*` to also flag
cases that never ran (`NOT_RUN`) or were killed mid-run, e.g. by a meta-job
hitting its walltime (`TIMEOUT_OR_KILLED`), which is not something exit
codes alone can distinguish.

### Batch Mode: One Boltz Call Per Protein, Not Per File

`create_single_case_script` runs one `boltz predict` process per YAML
file. At small-to-moderate scale that's fine, but every process pays a
fixed cost (Python/torch imports, loading the model checkpoint onto the
GPU, CUDA warmup) before it does any actual prediction — measured at
around 45-50s on an H100 MIG slice, on top of the ~25-30s of real GPU
inference. Paid once per file across hundreds of thousands of files, that
fixed cost can end up dominating total wall-clock time.

Boltz accepts a *directory* of YAML files as its input and loads the
checkpoint once for the whole directory. Since `BoltzYAMLGenerator`
already groups files into one subdirectory per protein (up to
`chunk_size` files each), that lines up naturally: `create_batch_case_script`
makes each *case* a whole subdirectory instead of a single file.

```python
from ln3d_pipeline.framework.meta_farm_integration import MetaFarmIntegration

MetaFarmIntegration.generate_table_dat_by_subdirectory(
    yaml_output_dir=config.get_full_yaml_output_path(),
    output_path="boltz2_farm/table.dat",
    relative_paths=False,
)

MetaFarmIntegration.create_batch_case_script(
    output_path="boltz2_farm/single_case.sh",
    out_dir="/path/to/shared/output",  # same --out_dir for every metajob
    boltz_extra_args="",  # e.g. "--use_msa_server" if compute nodes have internet
)
```

Because boltz can silently *skip* one bad file within a batch (e.g. a
ligand SMILES it can't embed a 3D conformer for) while the batch as a
whole still exits 0, per-file success isn't just "did the batch process
exit 0" — `STATUSES/status.$METAJOB_ID` still reports one line per batch
(case = subdirectory) for meta-farm's own tooling, but the finer-grained,
per-*file* record of what actually got produced lives in `RESULTS/` (see
below), including a `RESULTS/skipped.$METAJOB_ID.log` entry for any file
in the batch that produced no structure.

### Consolidating Results (and Staying Under a File-Count Quota)

At the scale batch mode is for (hundreds of thousands of cases), boltz's
own output layout becomes a problem independent of prediction correctness:
it writes roughly ten files per case (a structure file, a confidence JSON,
a per-residue pLDDT array, PAE/PDE matrices, an affinity JSON, plus several
files in its own internal `processed/` preprocessing cache) — a filesystem
file-count quota can be exhausted well before a size quota would be, since
none of these files are individually large.

After each batch completes, `create_batch_case_script` runs
`consolidate_case_result.py` once per file in that batch. For every case
that actually produced a structure, it:

1. Reads the confidence JSON, the per-residue pLDDT `.npz`, and the
   affinity JSON.
2. Appends one row for that case to `RESULTS/results.$METAJOB_ID.csv` —
   one CSV per metajob, not one shared file across every concurrent GPU
   job, to avoid interleaved/corrupted writes from many processes
   appending at once (the same reason `STATUSES` is per-metajob). Columns:
   `case`, `cif_path`, the scalar confidence metrics (`confidence_score`,
   `ptm`, `iptm`, `ligand_iptm`, `protein_iptm`, `complex_plddt`,
   `complex_iplddt`, `complex_pde`, `complex_ipde`), `plddt_per_residue`
   (the full per-residue array, JSON-encoded as a string — this is the one
   piece of larger, non-scalar data worth keeping; see below), and
   `affinity_pred_value` / `affinity_probability_binary`.
3. Only *after* that row is safely written does it delete the confidence
   JSON, pLDDT/PAE/PDE/pre-affinity `.npz` files, the affinity JSON, and
   this case's entries in boltz's `processed/` cache — leaving only the
   `.cif` structure file on disk. If parsing fails for any reason, nothing
   is deleted and no row is written, so a bug or malformed output can never
   silently lose data.

PAE and PDE (`pae_*.npz`/`pde_*.npz`) are the one thing dropped entirely
rather than kept or embedded: they're `O(residues²)` matrices, not
per-residue or scalar values, and embedding them as CSV cells at this
scale would make rows unmanageably large for data that's rarely used in
bulk triage. If you need them, don't run `consolidate_case_result.py`
after the fact and read them straight out of the pre-consolidation output
layout instead.

A batch's own internal preprocessing cache
(`boltz_results_<subdir>/processed/`), PyTorch Lightning's default
per-run logging (`boltz_results_<subdir>/lightning_logs/`), and boltz's
own scratch dir for server-computed MSAs (`boltz_results_<subdir>/msa/`,
which stays empty when every case already carries a precomputed `msa:`
reference) are all deleted as a whole once every file in that batch has
been individually handled — none of these are boltz's scientific output,
just its bookkeeping.

Once the farm has finished (or periodically, on one still running), combine
every metajob's CSV into one final table:

```bash
python -m ln3d_pipeline.framework.combine_results boltz2_farm/
python -m ln3d_pipeline.framework.combine_results boltz2_farm/ --output all_results.csv
```

This also combines every `RESULTS/skipped.*.log` into one list of
cases that produced no structure at all.

### If a Batch Crashes Mid-Write (Disk Quota, etc.)

The cleanup described above (delete a case's companion files right after
consolidating it; delete a batch's `processed/`/`lightning_logs/`/`msa/`
once every file in it has been handled) assumes each batch actually runs to
completion. If `boltz predict` itself dies mid-write - most commonly a full
filesystem (`OSError: [Errno 122] Disk quota exceeded`) - that cleanup never
runs for the batch in progress, and its cache is orphaned. At scale this
compounds: a full quota makes every new batch crash the same way, so
orphaned cache accumulates faster than anything reclaims it.

`create_batch_case_script` now (1) runs a defensive sweep
(`cleanup_batch_cache.py`) on a batch's directory *before* attempting it, so
any cache orphaned by a previous crashed attempt on that same subdir is
reclaimed first, including consolidating (not discarding) any case that had
actually finished before that earlier crash; and (2) checks live inode usage
(`df --output=ipcent`, not a cached quota report) before calling `boltz
predict`, deferring the batch (`DEFERRED_QUOTA` in `STATUSES`, picked up by
a later resubmit) instead of risking another destructive crash - see
`quota_guard_threshold_pct` on `create_batch_case_script` (default 97,
`None` to disable). The pre-existing end-of-batch cleanup also now goes
through the same conservative sweep instead of an unconditional `rm -rf
processed/`, fixing a real gap: a case whose structure is done but whose
affinity hasn't run yet is deliberately left in place (see
`consolidate_case_result.py`) so boltz can finish it later using
`pre_affinity_*.npz` - a blanket delete would have destroyed exactly that
file.

To clear an *already*-accumulated backlog (e.g. a farm that's been hitting
this for a while), run the sweep across a whole farm from the repo root,
with `-m` rather than by file path so that `ln3d_pipeline` is importable:

```bash
python -m scripts.cleanup_boltz_cache --out-dir /path/to/shared/out_dir --results-dir /path/to/farm/RESULTS
python -m scripts.cleanup_boltz_cache --out-dir /path/to/shared/out_dir --results-dir /path/to/farm/RESULTS --execute
```

Defaults to a dry run (reports what it would rescue/free) - pass `--execute`
to actually delete anything or write rescued rows. Conservative by design:
it only ever bulk-deletes `lightning_logs/` and `msa/` (never needed to
resume anything), and only touches `processed/` for cases it can first
confirm are safe - either already consolidated, or rescuable right now
because both a structure and an affinity result already exist for them. A
case that's still genuinely mid-flight is never touched. This script is
portable (takes `--out-dir`/`--results-dir` as plain arguments, no
hard-coded paths), so it can be copied to any cluster running a farm built
with this framework.

## Directory Structure

After generation, your output directory will look like:

```
output/
├── yamls/
│   ├── 0000/
│   │   ├── 0000_CPID001_UniProt001_P.yaml   (pilot)
│   │   ├── 0001_CPID002_UniProt001.yaml
│   │   ├── 0002_CPID003_UniProt001.yaml
│   │   └── ...
│   ├── 0001/
│   │   ├── 0003_CPID004_UniProt002_P.yaml   (pilot)
│   │   ├── 0004_CPID005_UniProt002.yaml
│   │   └── ...
│   └── ...
└── subdirectory_key.csv         (maps folders to proteins)
```

The subdirectory structure helps with job organization and management.

## YAML File Naming

Files are named with the pattern: `{file_id}_{ligand_id}_{protein_id}{suffix}`

- `file_id`: Zero-padded sequential file number
- `ligand_id`: Ligand/compound identifier from CSV
- `protein_id`: Protein identifier from CSV
- `suffix`: `_P.yaml` for pilot, `.yaml` for regular files

Pilot files (first in each chunk) generate MSA on the cluster.
Regular files reference the pilot's MSA for faster computation.

## Output

### Generated Files

1. **YAML Files**: Boltz-2 input structures for each protein-ligand pair
2. **subdirectory_key.csv**: Maps subdirectory codes to protein IDs
3. **Meta-farm table.dat**: List of jobs for parallelization (if generated)

### Statistics

The `generate()` method returns a dictionary with:
- `total_files`: Number of YAML files generated
- `total_folders`: Number of subdirectories created
- `output_dir`: Path to YAML output directory
- `key_file`: Path to subdirectory key CSV

## Customization

### Custom CSV Column Names

```python
config = BoltzConfig(
    input_csv="data.csv",
    output_dir="output",
    protein_id_column="Protein_ID",
    protein_seq_column="Sequence",
    ligand_id_column="Compound_ID",
    ligand_smiles_column="Canonical_SMILES",
)
```

### Custom File Naming

```python
config = BoltzConfig(
    input_csv="data.csv",
    output_dir="output",
    pilot_suffix="_pilot.yaml",
    regular_suffix="_calc.yaml",
)
```

### Custom Chain IDs

```python
config = BoltzConfig(
    input_csv="data.csv",
    output_dir="output",
    protein_chain_id="A",
    ligand_chain_id="B",
    affinity_binder="B",
)
```

## Examples

The example scripts from the standalone framework repository were not
brought in with it. The working example now is Ln3DP's own Stage A,
`ln3d_pipeline/generate_yamls.py`, which builds a `BoltzConfig` and drives
`BoltzYAMLGenerator` end to end. The repository's top-level `examples/`
directory holds input databases for the whole pipeline, not framework
scripts.

## Integration with Meta-Farm

After generating YAMLs, use meta-farm for parallelization:

```bash
# Initialize farm directory (done by scripts)
cd boltz2_farm

# Submit jobs (SIMPLE mode: one job per case)
submit.run -1

# Or META mode with N metajobs
submit.run 100

# Check status
query.run

# Resubmit failed cases
resubmit.run
```

## Performance Considerations

### Chunk Size
- Larger chunks = fewer pilot files = more MSA calculations
- Smaller chunks = more pilot files = more overhead
- Typical: 100-1000 ligands per protein chunk

### File Organization
- Subdirectories limit number of files per directory (improves filesystem performance)
- Adjust by changing padding width in generation logic if needed

### MSA Paths
- Pilot files don't include MSA (they generate it on cluster)
- Regular files reference pilot's MSA (faster computation)
- Ensure MSA template path is accessible from compute nodes

## Troubleshooting

### Missing CSV columns
Ensure your CSV has all required columns or customize column names in config.

### Invalid data
Use `.filter_data()` to remove rows with missing sequences or SMILES.

### MSA path issues
Verify the MSA template path matches your cluster's actual output locations.

### Permission errors
Make sure output directory is writable and meta-farm scripts are executable.

## License

Part of Ln3DP, and covered by its MIT licence. See [`LICENSE`](../LICENSE).

## Support

The framework is maintained as part of Ln3DP. See
[`CONTRIBUTING.md`](../CONTRIBUTING.md) for how to raise an issue.
