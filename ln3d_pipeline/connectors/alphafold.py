"""
AlphaFold2, behind the Predictor protocol (paper section 2.4).

AlphaFold2 is not here as a fallback for targets the retrieval hierarchy
misses. A 2,790-target survey of the historical DrugBank run resolved 99.0%
of them from PDB, AlphaFold DB and SWISS-MODEL, so a fallback would serve
about 1% of cases and would not be worth a GPU farm.

It is here because **a user may want AlphaFold2 instead of Boltz-2**, which
is an ordinary request: AlphaFold2 is the established, heavily benchmarked
tool for protein structure, and someone comparing the two, or reproducing
earlier AlphaFold2 work, needs to be able to choose it. That makes the
backend a user-facing choice rather than a consequence of the input's ligand
type, which is the one genuinely new thing this connector introduces.

**What it cannot do.** AlphaFold2 and AlphaFold2-multimer model proteins and
nothing else. There is no small-molecule pathway -- no ligand, no binding
affinity. So "use AlphaFold2 instead of Boltz-2" is available for a
protein--protein complex or a protein on its own, and is simply not
available for a small-molecule ligand. The pipeline refuses that combination
up front, in `ln3dp-check`, rather than discovering it inside a farm job.

**Which AlphaFold2, specifically, and with which dependencies.** Both halves
of that sentence are findings rather than preferences, and both cost real
time to establish. Verified on Nibi, 2026-12-08:

1. `pip install --no-index alphafold==2.3.2` cannot succeed here. The wheel
   is in the Alliance wheelhouse but **none of its pinned dependencies are
   installable on Python 3.11** -- dm-tree 0.1.6 ships only cp37 and cp310
   builds, and tensorflow 2.11.0 and scipy 1.7.0 are absent entirely. Every
   pin was checked individually. What installs is `alphafold_colabfold`
   2.3.4: the same network and the same CC BY 4.0 weights with ColabFold's
   data pipeline, and the variant built to consume precomputed MSAs, which
   is this pipeline's default mode.

2. **Its default dependency resolution is broken, and quietly.** Installed
   plainly, it pulls numpy 2.4.2 and jax 0.10.2, and in that combination
   AlphaFold2's *monomer* path works while its **multimer path raises** --
   `np.string_` was removed in numpy 2.0, and `np.sum(generator)` stopped
   being accepted. Both live in `msa_pairing.py`, reached only when folding
   a complex. A farm built on the default install would therefore fold
   single chains happily for hours and fail every protein--protein case.
   jax 0.10 in turn *requires* numpy >= 2, so the fix is a matched older
   stack: **numpy < 2, jax 0.4.28, jaxlib 0.4.28+cuda12, dm-haiku 0.0.11**.
   `ln3dp-doctor` prints the exact command.

**Its own virtualenv.** Not for the usual numpy reason -- pinned as above it
runs on numpy 1.26.4, the same as this project. It is the GPU stack that
cannot be shared: AlphaFold2 needs jaxlib built against CUDA 12, Boltz-2
needs torch's own CUDA runtime, and two frameworks each shipping their own
CUDA libraries in one interpreter is the conflict. So it is reached as a
subprocess through `run_in_venv`, which scrubs PYTHONPATH and VIRTUAL_ENV so
our packages cannot leak back in through the side door.

One compatibility shim is still needed and is narrow enough to be safe:
biopython 1.80 removed `Bio.Data.SCOPData`, whose single use in AlphaFold2 is
one 3-letter-to-1-letter residue dictionary in `mmcif_parsing.py`. The same
mapping lives in `Bio.Data.PDBData`, and no biopython below 1.80 has a
Python 3.11 build, so aliasing it is the only route. It is applied in
`af2_runner._install_compatibility_shims`.

**The MSA decision.** Stock AlphaFold2 builds its own alignments with
jackhmmer and HHblits against UniRef90, MGnify and BFD -- roughly 1-6 CPU
hours per sequence, which is why ColabFold exists. This pipeline already
computes MSAs for Boltz-2 and caches them by sequence hash, so by default
AlphaFold2 is given those instead (`MSA_MODE_REUSE`), and no database is
read at all.

That default is cheap, but the reason to prefer it is scientific: feeding
both backends the *same* alignment isolates the model as the variable, which
is what makes an AlphaFold2-against-Boltz-2 comparison mean anything. The
native pipeline stays available as `MSA_MODE_NATIVE` for anyone who needs
stock AlphaFold2 behaviour, and the mode used is recorded per case so the
two can never be confused in a results table.

Conversion between the two formats is lossless, which had to be checked
rather than assumed: the cache stores ColabFold's a3m as CSV, and a3m
encodes insertions relative to the query as **lowercase letters**. Had that
casing been flattened, the deletion matrix AlphaFold2 derives from it would
have been silently zeroed and every prediction quietly degraded. Measured
against real cached alignments, 1,968 of 16,383 rows in one and 12,117 of
13,076 in another carry lowercase, and it survives the round trip.

**Multimer pairing.** AlphaFold2-multimer pairs each chain's alignment by
species, and that pairing is most of what makes multimer prediction work.
The cache has no species: ColabFold stores a numeric pairing key instead.
Rather than pairing the rows ourselves, the key is rendered *as* a species
identifier in each row's description, which is where AlphaFold2's own
`msa_pairing` looks -- so its tested code does the pairing and reproduces
ColabFold's exactly. See `af2_runner.pairing_description`, which explains
why that is sound rather than a trick.

The conversion helpers live in `af2_runner` rather than here, because the
farm's prepare step runs them as a standalone script under an interpreter
that cannot import this package. They are re-exported below so callers and
tests have one obvious place to find them.
"""

from pathlib import Path
from typing import Iterable, Tuple

from ln3d_pipeline.config import cluster_settings
from ln3d_pipeline.connectors.af2_runner import (  # re-exported; see header
    GAP_CHARACTERS,
    UNPAIRED_KEY,
    UnsupportedByAlphaFold,
    a3m_is_lossless,
    check_alignment_widths,
    msa_csv_to_a3m,
    pairing_description,
    read_msa_csv,
)
from ln3d_pipeline.connectors.antibody import venv_distribution_version
from ln3d_pipeline.connectors.base import (
    Availability,
    ExecutionEnvironment,
    FarmResources,
    Predictor,
    site_remedy,
    venv_python,
)

__all__ = [
    "GAP_CHARACTERS",
    "MSA_MODES",
    "MSA_MODE_NATIVE",
    "MSA_MODE_REUSE",
    "UNPAIRED_KEY",
    "AlphaFold2Predictor",
    "UnsupportedByAlphaFold",
    "a3m_is_lossless",
    "check_alignment_widths",
    "msa_csv_to_a3m",
    "pairing_description",
    "read_msa_csv",
]

#: Give AlphaFold2 the alignments this pipeline already computed. Default.
MSA_MODE_REUSE = "reuse"
#: Let AlphaFold2 run jackhmmer/HHblits against the CVMFS databases.
MSA_MODE_NATIVE = "native"

MSA_MODES = (MSA_MODE_REUSE, MSA_MODE_NATIVE)

#: Failures that will recur on every case in the batch, so the batch stops
#: rather than reporting a few hundred identical per-case skips. These are
#: the codes `retry_policy.SYSTEMIC_REASONS` already treats that way.
SYSTEMIC_CASE_REASONS = ("MISSING_PARAMS", "AF2_IMPORT_FAILURE")


class AlphaFold2Predictor(Predictor):
    """Protein structure prediction with AlphaFold2 and AlphaFold2-multimer."""

    name = "alphafold2"
    role = "Protein structure prediction (needs its own virtualenv)"
    paper_section = "2.4"
    farm_prefix = "af2_farm"

    # Proteins only. No small_molecule, and the omission is the point: there
    # is no ligand pathway in AlphaFold2 at all, so a user who asks for it on
    # a small-molecule row has asked for something impossible and should be
    # told, not silently rerouted to Boltz-2 and given a result attributed to
    # the wrong backend.
    ligand_types = ("protein",)

    # Not a pyproject extra: the Alliance wheelhouse build is not on PyPI, so
    # `pip install ln3d-pipeline[alphafold]` could not work off-cluster and
    # would be a promise this project cannot keep.
    extra = ""
    environment = ExecutionEnvironment.VENV

    #: Either distribution satisfies this connector: both install the
    #: `alphafold` package, and only their data pipelines differ.
    DISTRIBUTIONS = ("alphafold_colabfold", "alphafold")

    @property
    def venv(self) -> Path:
        return Path(cluster_settings.ALPHAFOLD2_VENV).expanduser()

    def _installed_version(self):
        for distribution in self.DISTRIBUTIONS:
            found = venv_distribution_version(self.venv, distribution)
            if found:
                return found
        return None

    @property
    def params(self) -> Path:
        return Path(cluster_settings.ALPHAFOLD2_PARAMS).expanduser()

    @property
    def databases(self) -> Path:
        return Path(cluster_settings.ALPHAFOLD2_DATABASES).expanduser()

    def resources(self) -> FarmResources:
        # Read when called rather than at import, so a test or a caller that
        # overrides a setting is not ignored -- see cluster_settings' header.
        return FarmResources(
            cpus_per_task=cluster_settings.ALPHAFOLD2_CPUS_PER_TASK,
            mem=cluster_settings.ALPHAFOLD2_MEM_PER_TASK,
            runtime=cluster_settings.ALPHAFOLD2_RUNTIME,
            gpu_spec=cluster_settings.ALPHAFOLD2_GPU_SPEC,
        )

    def supports(self, ligand_type, msa_mode: str = MSA_MODE_REUSE) -> Tuple[bool, str]:
        """Whether this backend can model a case, and why not when it cannot.

        Returns a reason rather than just False because every caller needs
        to explain the refusal to someone -- `ln3dp-check` to a user reading
        a report, the router to a log.
        """
        if msa_mode not in MSA_MODES:
            return False, (
                f"unknown MSA mode {msa_mode!r}; expected one of {', '.join(MSA_MODES)}"
            )
        kind = str(ligand_type) if ligand_type else ""
        if kind and kind not in self.ligand_types:
            return False, (
                f"AlphaFold2 models proteins only, and this case's ligand is "
                f"{kind!r}. There is no small-molecule or nucleic-acid pathway in "
                f"AlphaFold2 -- use Boltz-2 for this row."
            )
        return True, ""

    def missing_requirements(self, msa_mode: str = MSA_MODE_REUSE) -> Iterable[str]:
        """Everything needed but absent, so one report can list them together."""
        if venv_python(self.venv) is None:
            yield f"no virtualenv at {self.venv}"
        elif self._installed_version() is None:
            yield f"virtualenv at {self.venv} has no alphafold installed"
        if not self.params.is_dir():
            yield f"no model parameters at {self.params}"
        if msa_mode == MSA_MODE_NATIVE and not self.databases.is_dir():
            yield f"no sequence databases at {self.databases} (needed only in native MSA mode)"

    def availability(self) -> Availability:
        missing = list(self.missing_requirements())
        version = self._installed_version()
        install = site_remedy(
            "module load python/3.11.5\n"
            f"    virtualenv --no-download {self.venv}\n"
            f"    {self.venv}/bin/pip install --no-index alphafold_colabfold==2.3.4\n"
            f"    {self.venv}/bin/pip install --no-index 'numpy<2' jax==0.4.28 \\\n"
            "        jaxlib==0.4.28+cuda12.cudnn89.computecanada dm_haiku==0.0.11\n",
            # The same pins from PyPI, where jax's cuda12 extra brings the
            # matching jaxlib and CUDA libraries. Each version is checked to
            # exist there; the combination was verified on the wheelhouse.
            f"python3.11 -m venv {self.venv}\n"
            f"    {self.venv}/bin/pip install alphafold-colabfold==2.3.4\n"
            f"    {self.venv}/bin/pip install 'numpy<2' 'jax[cuda12]==0.4.28' dm-haiku==0.0.11\n"
            "    The pins verified on the Alliance wheelhouse, taken from PyPI\n"
            "    instead -- that route itself is untested. Needs an NVIDIA GPU.\n",
        )
        remedy = (
            install +
            "    Both lines are required. NOT `alphafold==2.3.2`: its pins are\n"
            "    uninstallable on Python 3.11. And NOT the default dependency\n"
            "    resolution, which gives numpy 2 + jax 0.10 -- that folds single\n"
            "    chains fine and raises on every multimer, inside msa_pairing.\n"
            "    Keep it OUT of this project's venv: jaxlib ships its own CUDA\n"
            "    runtime and cannot share an interpreter with Boltz-2's torch.\n"
            f"    Download the CC BY 4.0 parameters (~3.8 GB) to {self.params}"
            + site_remedy(" on a\n    LOGIN node; compute nodes have no internet.\n", ".\n") +
            "    Override these with LN3DP_ALPHAFOLD2_VENV and LN3DP_ALPHAFOLD2_PARAMS."
        )
        detail = self.role
        if missing:
            detail = f"{self.role}; missing: {'; '.join(missing)}"
        return Availability(
            name=self.name,
            installed=not missing,
            version=version or "",
            detail=detail,
            remedy=remedy,
        )

    def write_runner(self, farm_dir, out_dir, **options) -> None:
        """Write AlphaFold2's `single_case.sh` into `farm_dir`.

        Per *case* rather than per directory, which is the one structural
        difference from Boltz-2's runner. Boltz folds a whole directory in one
        invocation to amortise its checkpoint load; AlphaFold2 has no such
        batch mode, so the loop lives in the shell. The contract with Stage C
        is unchanged -- `table.dat` and `STATUSES/status.*` -- which is what
        makes a second backend cheap.

        Each case is prepared by **this** project's interpreter and folded by
        AlphaFold2's, with the leaky variables scrubbed in between. `env -u`
        rather than inheritance is the shell equivalent of
        `base.clean_environment`, and it is not optional: `module load` sets
        PYTHONPATH and our virtualenv sets VIRTUAL_ENV, so an inherited
        environment would put this project's numpy ahead of AlphaFold2's and
        the separate venv would have bought nothing.

        A case that fails is logged to `RESULTS/skipped.$METAJOB_ID.log` with
        its reason and the batch carries on -- the Phase 2 lesson that a
        per-case failure inside a successful batch must not be invisible.
        A *systemic* failure is different: no parameters, or AlphaFold2 not
        importable, will recur on every remaining case, so the batch stops and
        reports that reason instead of grinding out hundreds of identical
        skips.
        """
        farm_dir = Path(farm_dir)
        runner = Path(__file__).resolve().parent / "af2_runner.py"
        python = self.venv / "bin" / "python"
        work_root = Path(out_dir) / "af2_inputs"

        quota_threshold = options.get("quota_guard_threshold_pct")
        if quota_threshold is not None:
            quota_open = f'''
# Quota guard: live inode usage, not a cached site quota report. A batch that
# dies mid-write from a full filesystem is worse than one not run at all.
INODE_PCT=`df --output=ipcent {out_dir} 2>/dev/null | tail -1 | tr -dc '0-9'`
if [ -n "$INODE_PCT" ] && [ "$INODE_PCT" -ge {quota_threshold} ]; then
  echo "Case $ID: deferred - inode usage at ${{INODE_PCT}}% (>= {quota_threshold}%)" >> LOGS/log.$METAJOB_ID
  echo $ID 1 DEFERRED_QUOTA >> STATUSES/status.$METAJOB_ID
else
'''
            quota_close = "\nfi\n"
        else:
            quota_open = ""
            quota_close = ""

        model = options.get("af2_model", "")
        recycles = int(options.get("af2_recycles", 3))

        script = f'''#!/bin/bash
# A single case = one directory batch of YAML files, folded by AlphaFold2.
# Generated by ln3d_pipeline.connectors.alphafold.

TABLE1=$1
i1=$2

# Total number of cases:
if test -z $N_cases
  then
  N_cases=`cat "$TABLE1" | wc -l`
  fi

# Exit if case ID is out of range
if test $i1 -lt 1 -o $i1 -gt $N_cases
  then
  exit
  fi

# Extract the $i1-th line from table
LINE=`sed -n ${{i1}}p $TABLE1`

ID=`echo "$LINE" | cut -d" " -f1`
SUBDIR=`echo "$LINE" | cut -d" " -f2-`
SUBDIR_NAME=`basename "$SUBDIR"`

# Names this worker's STATUSES, RESULTS and LOGS files: the array task
# under Slurm, or LN3DP_WORKER_ID from an executor with no scheduler.
METAJOB_ID=${{LN3DP_WORKER_ID:-${{SLURM_ARRAY_JOB_ID}}_${{SLURM_ARRAY_TASK_ID}}}}

mkdir -p LOGS RESULTS STATUSES

echo "Case $ID: folding directory $SUBDIR with AlphaFold2"
{quota_open}
WORK_DIR={work_root}/$SUBDIR_NAME
N_FOLDED=0
STATUS=0
REASON="OK"
LAST_REASON=""

for YAML_FILE in "$SUBDIR"/*.yaml; do
  [ -e "$YAML_FILE" ] || continue
  STEM=`basename "$YAML_FILE" .yaml`

  # Prepare in THIS project's environment: it is what can read the cached
  # alignments and knows the a3m conversion.
  PREP_OUT=$( python3 {runner} prepare --yaml "$YAML_FILE" --work-dir "$WORK_DIR" 2>&1 )
  if [ $? -ne 0 ]; then
    CASE_REASON=`echo "$PREP_OUT" | grep -o 'REASON=[A-Z0-9_]*' | head -1 | cut -d= -f2`
    [ -z "$CASE_REASON" ] && CASE_REASON="EXCEPTION"
    echo -e "$STEM\\t$CASE_REASON" >> RESULTS/skipped.$METAJOB_ID.log
    echo "$PREP_OUT" >> LOGS/log.$METAJOB_ID
    LAST_REASON="$CASE_REASON"
    continue
  fi
  CASE_JSON=`echo "$PREP_OUT" | tail -1`

  # Fold in AlphaFold2's own environment, with ours scrubbed. Inheriting it
  # would put this project's packages ahead of AlphaFold2's.
  FOLD_OUT=$( env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV -u CONDA_PREFIX \\
      {python} {runner} predict \\
      --case-json "$CASE_JSON" \\
      --params {self.params} \\
      --out-dir {out_dir}/$SUBDIR_NAME \\
      --results-csv RESULTS/results.$METAJOB_ID.csv \\
      --model "{model}" \\
      --recycles {recycles} 2>&1 )
  FOLD_STATUS=$?
  echo "$FOLD_OUT" >> LOGS/log.$METAJOB_ID

  if [ $FOLD_STATUS -eq 0 ]; then
    N_FOLDED=$((N_FOLDED + 1))
  else
    CASE_REASON=`echo "$FOLD_OUT" | grep -o 'REASON=[A-Z0-9_]*' | head -1 | cut -d= -f2`
    [ -z "$CASE_REASON" ] && CASE_REASON="EXCEPTION"
    echo -e "$STEM\\t$CASE_REASON" >> RESULTS/skipped.$METAJOB_ID.log
    LAST_REASON="$CASE_REASON"
    # Systemic: every remaining case fails the same way, so stop here and
    # report it rather than filling the log with identical skips.
    case "$CASE_REASON" in
      {"|".join(SYSTEMIC_CASE_REASONS)})
        STATUS=1
        REASON="$CASE_REASON"
        break
        ;;
    esac
  fi

  # The prepared a3m files are large and regenerable. Deleting them as we go
  # keeps peak inode use proportional to concurrency rather than to the size
  # of the batch.
  rm -rf "$WORK_DIR/$STEM"
done

rmdir "$WORK_DIR" 2>/dev/null

# A batch that folded nothing is a failure even though the loop above exited
# cleanly: without this it would be recorded OK and never retried.
if [ $STATUS -eq 0 ] && [ $N_FOLDED -eq 0 ]; then
  STATUS=1
  if [ -n "$LAST_REASON" ]; then REASON="$LAST_REASON"; else REASON="NO_OUTPUT"; fi
fi

echo $ID $STATUS $REASON >> STATUSES/status.$METAJOB_ID
{quota_close}
# Deliberately no trailing "exit": task.run invokes this script with `source`,
# so an exit here would end task.run's own loop after one batch instead of
# ending this case -- which once turned every one of 358 metajobs into "one
# batch per job" in production.
'''
        farm_dir.mkdir(parents=True, exist_ok=True)
        script_path = farm_dir / "single_case.sh"
        script_path.write_text(script)
        script_path.chmod(0o755)
