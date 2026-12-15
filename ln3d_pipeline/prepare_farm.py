"""
Stage B driver (also reused by Stage C to build each retry round): build a
META-Farm `boltz2_farm/` directory in batch mode (one case = one YAML-chunk
subdirectory) for a given set of cases, and submit it.

NOTE on submit_farm(): this calls META-Farm's own `submit.run N` (META
mode) rather than driving `sbatch` directly, since submit.run's dynamic
workload-balancing and per-metajob STATUSES/OUTPUT/MISC bookkeeping is real,
non-trivial behavior this project should not reimplement. Per this
project's plan, submit.run's exact stdout/MISC output on this cluster
("Nibi") has not yet been empirically verified — job-id extraction below is
a best-effort reading of MISC/jobids falling back to stdout parsing. Verify
both against a small real test farm before relying on this for a production
run; if job-id capture proves unreliable, the fallback is to drive `sbatch`
directly against job_script.sh (see the plan's verification notes) — not
implemented here since it isn't needed unless submit.run's approach fails
in practice.
"""

import argparse
import csv
import json
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

from ln3d_pipeline.connectors import PREDICTORS
from ln3d_pipeline.connectors.base import FarmResources
from ln3d_pipeline.framework.meta_farm_integration import MetaFarmIntegration
from ln3d_pipeline.slurm_utils import submit_sbatch

from ln3d_pipeline.config.cluster_settings import (
    MAIL_TYPE,
    MAIL_USER,
    MATERIALIZE_INPUTS,
    MODULES,
    OUTPUT_FORMAT,
    PROJECT_ROOT,
    QUOTA_GUARD_THRESHOLD_PCT,
    RUNTIME_STAGE_C,
    SLURM_ACCOUNT,
    VENV_PATH,
)

STAGE_C_SCRIPT = PROJECT_ROOT / "slurm" / "stage_c_orchestrate.sh"

_JOBID_RE = re.compile(r"Submitted batch job (\d+)")


def write_table_dat(
    farm_dir: Path,
    yaml_root: Path,
    subdir_names: Optional[List[str]] = None,
) -> int:
    """
    Write table.dat listing one case per YAML-chunk subdirectory, using
    absolute paths for the subdirectory column.

    Absolute, not relative, deliberately: the generated single_case.sh
    (MetaFarmIntegration.create_batch_case_script) calls
    `boltz predict "$SUBDIR" ...` with no other path prefix, and task.run
    executes it with cwd = the farm directory (a sibling of yaml_root, not
    yaml_root itself, and not necessarily anything predictable) — a bare
    subdirectory name like "0" fails there with "Path '0' does not exist"
    (found via an actual end-to-end farm run). Passing an already-absolute
    name back in (as Stage C does for a retry round) is a no-op here:
    Path.__truediv__ discards the left side when the right is absolute.

    Unlike MetaFarmIntegration.generate_table_dat_by_subdirectory (which
    always lists every subdirectory under yaml_root and writes paths
    relative to it), this accepts an explicit subset — used by Stage C to
    build a retry round containing only the still-failing cases.

    Returns the number of cases written.
    """
    yaml_root = Path(yaml_root)
    if subdir_names is None:
        subdir_names = sorted(p.name for p in yaml_root.iterdir() if p.is_dir())

    farm_dir = Path(farm_dir)
    farm_dir.mkdir(parents=True, exist_ok=True)
    with open(farm_dir / "table.dat", "w") as f:
        for case_id, name in enumerate(subdir_names, 1):
            f.write(f"{case_id} {yaml_root / name}\n")
    return len(subdir_names)


def write_job_script(path: Path, resources: FarmResources,
                    dependency: Optional[str] = None) -> None:
    """
    Write job_script.sh with the full SBATCH/module/venv setup this pipeline
    needs. Deliberately not built on
    MetaFarmIntegration.create_sample_job_script, which only generates the
    generic task.run boilerplate with no concept of GPU requests, modules,
    or a project venv — those were hand-added in every script in the old
    03-06-2026-boltz2-run and are centralized here instead.

    Resources come from the backend rather than from globals, because they
    differ in kind: Boltz-2 wants a GPU, HADDOCK3 is CPU-parallel. A CPU
    backend gets **no** --gpus-per-node directive at all; an empty or zero
    one is a submission error, not a way of asking for nothing.

    The venv sourced here is always the PROJECT's, even for a backend that
    lives in its own. The job runs this pipeline's orchestration and
    consolidation code; the backend's own environment is entered by the
    runner script, per-command.

    `dependency` is a raw Slurm dependency expression such as
    `afterok:123:124`. It exists for one case and it is structural rather
    than cosmetic: HADDOCK3 docks coordinates that a **GPU** farm produces,
    and a CPU docking farm cannot fold them itself. Holding the docking farm
    behind the folding farm is what lets the two run with the resources each
    actually needs. `afterok` rather than `afterany` deliberately -- docking
    against structures that were never written is not a degraded run, it is
    a meaningless one.
    """
    module_lines = "".join(f"module load {m}\n" for m in MODULES)
    gpu_line = f"#SBATCH --gpus-per-node={resources.gpu_spec}\n" if resources.gpu_spec else ""
    dependency_line = f"#SBATCH --dependency={dependency}\n" if dependency else ""
    content = f"""#!/bin/bash
#SBATCH -A {SLURM_ACCOUNT}
#SBATCH -t {resources.runtime}
{dependency_line}{gpu_line}#SBATCH --cpus-per-task={resources.cpus_per_task}
#SBATCH --mem={resources.mem}
#SBATCH --mail-user={MAIL_USER}
#SBATCH --mail-type={MAIL_TYPE}

{module_lines}source {VENV_PATH}/bin/activate

task.run
"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    path.chmod(0o755)


def build_farm(
    farm_dir: Path,
    yaml_root: Path,
    out_dir: Path,
    *,
    predictor=None,
    subdir_names: Optional[List[str]] = None,
    mem: Optional[str] = None,
    dependency: Optional[str] = None,
    output_format: Optional[str] = None,
    materialize_inputs: Optional[bool] = None,
) -> int:
    """
    Build a complete farm directory (table.dat, single_case.sh,
    job_script.sh, config.h) for the given YAML-chunk subdirectories under
    yaml_root (all of them, if subdir_names is None).

    `predictor` is the backend this farm runs; it supplies the scheduler
    resources and, in time, the runner script. Defaults to Boltz-2 so
    existing callers and tests keep working unchanged.

    `mem` overrides the backend's memory request, which is how Stage C builds
    the bumped-memory retry round.

    `output_format` is where this farm's structures go: "files" leaves them
    on disk as before, "sqlite" or "zip" moves each one into a per-metajob
    container as it is consolidated. Defaults to the cluster setting, so a
    retry round built by Stage C inherits the same choice as the round it is
    retrying -- a run that changed format halfway would scatter its
    structures across two incompatible stores.

    Returns the number of cases in the farm.
    """
    import dataclasses

    if predictor is None:
        predictor = PREDICTORS["boltz"]
    resources = predictor.resources()
    if mem is not None:
        resources = dataclasses.replace(resources, mem=mem)

    farm_dir = Path(farm_dir)
    n_cases = write_table_dat(farm_dir, yaml_root, subdir_names)

    # The backend writes its own runner. Until AlphaFold2 there was only one
    # kind, and this call was Boltz's batch script spelled out here; a second
    # backend that runs a different program entirely is what moved it behind
    # the Predictor interface.
    if output_format is None:
        output_format = OUTPUT_FORMAT
    if materialize_inputs is None:
        materialize_inputs = MATERIALIZE_INPUTS
    # yaml_root is <run_dir>/yamls for every caller including Stage C's retry
    # rounds, which pass a round-specific root; the manifest lives beside the
    # run, so it is the run directory the runner needs, not the chunk tree.
    predictor.write_runner(
        farm_dir, out_dir,
        quota_guard_threshold_pct=QUOTA_GUARD_THRESHOLD_PCT,
        output_format=output_format,
        materialize_run_dir=str(Path(yaml_root).parent) if materialize_inputs else None,
    )
    write_job_script(farm_dir / "job_script.sh", resources, dependency=dependency)
    MetaFarmIntegration.create_config_h(
        output_path=str(farm_dir / "config.h"),
        whole_node=False,
        njobs_max=998,
    )
    return n_cases


def submit_farm(farm_dir: Path, n_cases: int) -> List[str]:
    """
    Submit a prepared farm directory via META-Farm's `submit.run N` (META
    mode), requesting one metajob per case up to the per-user job-count
    cap (matching config.h's njobs_max=998, and the pattern used in the
    original hand-run 03-06-2026-boltz2-run farm).

    Returns the list of submitted SLURM job ids (one per metajob), for use
    in `sbatch --dependency=afterany:<id1>:<id2>:...`.
    """
    farm_dir = Path(farm_dir)
    n_metajobs = min(n_cases, 998)

    result = subprocess.run(
        ["submit.run", str(n_metajobs)],
        cwd=farm_dir,
        capture_output=True,
        text=True,
        check=True,
    )

    jobids_file = farm_dir / "MISC" / "jobids"
    if jobids_file.exists():
        job_ids = [line.strip() for line in jobids_file.read_text().splitlines() if line.strip()]
        if job_ids:
            return job_ids

    job_ids = _JOBID_RE.findall(result.stdout)
    if not job_ids:
        raise RuntimeError(
            "Could not determine submitted job id(s) from either MISC/jobids "
            f"or submit.run's stdout.\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
    return job_ids


def _read_subdirectory_key(run_dir: Path) -> Dict[str, str]:
    """subdir_code -> target_id, from BoltzYAMLGenerator's subdirectory_key.csv."""
    mapping = {}
    with open(Path(run_dir) / "subdirectory_key.csv", newline="") as f:
        for row in csv.DictReader(f):
            mapping[row["subdir_code"]] = row["target_id"]
    return mapping


def read_subdirectory_backends(run_dir: Path) -> Dict[str, str]:
    """subdir_code -> backend name, from subdirectory_key.csv.

    A key file written before backends existed has no such column; those
    subdirectories are Boltz-2's, which is what the pipeline did at the time.
    """
    mapping = {}
    with open(Path(run_dir) / "subdirectory_key.csv", newline="") as f:
        for row in csv.DictReader(f):
            mapping[row["subdir_code"]] = (row.get("backend") or "boltz").strip() or "boltz"
    return mapping


def backend_output_dir(run_dir: Path, backend: str) -> Path:
    """Where a backend writes its raw per-case output.

    Separate trees per backend: their layouts differ (Boltz writes
    boltz_results_<subdir>/predictions/<stem>/, HADDOCK3 writes a run
    directory of numbered module steps), and each backend's consolidator
    knows only its own.
    """
    return Path(run_dir) / f"{backend}_output"


def _read_msa_failure_uids(run_dir: Path) -> set:
    fail_log = Path(run_dir) / "msa_precompute_failures.log"
    if not fail_log.exists():
        return set()
    uids = set()
    for line in fail_log.read_text().splitlines():
        if line.strip():
            uids.add(line.split("\t", 1)[0])
    return uids


def gate_msa_failures(run_dir: Path) -> List[str]:
    """
    Return the subdirectory names to EXCLUDE from round 1 because their
    protein's MSA failed to precompute (ln3d_pipeline.framework.precompute_msas
    already retried each one with backoff before giving up). These cases
    would otherwise silently run with no MSA at all and no
    --use_msa_server fallback (this pipeline runs Mode 2 exclusively), so
    they're excluded up front rather than submitted to fail unpredictably.

    Writes run_dir/msa_excluded_subdirs.csv (subdir_code, target_id) so
    Stage D can attribute these to a FAILED_MSA_PRECOMPUTE status per pair.
    """
    run_dir = Path(run_dir)
    subdir_to_uniprot = _read_subdirectory_key(run_dir)
    failed_uids = _read_msa_failure_uids(run_dir)
    excluded = sorted(subdir for subdir, uid in subdir_to_uniprot.items() if uid in failed_uids)

    with open(run_dir / "msa_excluded_subdirs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["subdir_code", "target_id"])
        for subdir in excluded:
            writer.writerow([subdir, subdir_to_uniprot[subdir]])
    return excluded


def main() -> None:
    """
    CLI entry point for building and submitting round 1's farm and
    initializing orchestration_state.json. Invoked once MSA precompute and
    patching have already run against run_dir:

        python -m ln3d_pipeline.prepare_farm --run-dir <RUN_DIR> --max-rounds <N>

    Where that happened decides who invokes this. The ColabFold server
    needs internet and almost no CPU, so precompute runs inline on the
    login node and bin/submit_pipeline.sh calls this next, in the same
    shell. A local MMseqs2 search needs a compute node, so the MSA stage
    becomes its own job and this runs as a job too, held behind it --
    which is why --chain-stage-c exists. Either way this reads the same
    finished cache and failure log.
    """
    from ln3d_pipeline import orchestration_state as state_mod

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--max-rounds", required=True, type=int)
    parser.add_argument(
        "--chain-stage-c", action="store_true",
        help="Submit Stage C held behind this round's farm jobs, and report its "
             "job id. Stage B knows the job ids, so it is the only thing that "
             "can do this -- and when Stage B itself runs as a job (because a "
             "local MSA search had to), there is no login-node script left to "
             "do it instead.",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    yaml_root = run_dir / "yamls"

    excluded = set(gate_msa_failures(run_dir))
    # From subdirectory_key.csv, not from listing yamls/. Stage A is the
    # authority on which batches exist, and a run that materialises its
    # YAMLs per batch has nothing on disk to list -- while the key file says
    # the same thing either way. Everything else here already read it
    # (gate_msa_failures, read_subdirectory_backends); this was the one
    # place still asking the filesystem.
    all_subdirs = sorted(read_subdirectory_backends(run_dir))
    included = [s for s in all_subdirs if s not in excluded]

    # One farm per backend. Stage A has already guaranteed a subdirectory
    # holds a single backend's cases (it groups by backend AND target), so
    # this only has to split the list -- never a chunk.
    backends = read_subdirectory_backends(run_dir)
    by_backend: Dict[str, List[str]] = {}
    for subdir in included:
        by_backend.setdefault(backends.get(subdir, "boltz"), []).append(subdir)

    unregistered = sorted(set(by_backend) - set(PREDICTORS))
    if unregistered:
        raise SystemExit(
            f"subdirectory_key.csv names backend(s) {', '.join(unregistered)}, which are not "
            f"registered. Known: {', '.join(sorted(PREDICTORS))}. Run `ln3dp-doctor`."
        )

    farm_dirs: List[str] = []
    job_ids: List[str] = []
    n_cases_total = 0
    per_backend = {}

    # Order matters, and not for tidiness. HADDOCK3 docks *coordinates*,
    # which a GPU folding farm produces, and a CPU docking farm cannot
    # produce for itself. So every structure-producing backend is built and
    # submitted first, and the docking farm is held behind their jobs with a
    # Slurm dependency.
    #
    # `sorted` happened to put "boltz" before "haddock3" alphabetically,
    # which is luck rather than a guarantee: "alphafold2" sorts first and a
    # backend named "aardvark3" would break it. The order is stated here
    # instead.
    def submission_order(name):
        return (1 if PREDICTORS[name].produces_structures_for_docking is False else 0, name)

    for backend in sorted(by_backend, key=submission_order):
        predictor = PREDICTORS[backend]
        farm_dir = run_dir / "round_1" / predictor.farm_prefix
        dependency = None
        if predictor.produces_structures_for_docking is False and job_ids:
            # afterok, not afterany: docking against structures that were
            # never written is not a degraded run, it is a meaningless one.
            dependency = "afterok:" + ":".join(job_ids)
        n_cases = build_farm(
            farm_dir, yaml_root, backend_output_dir(run_dir, backend),
            predictor=predictor, subdir_names=by_backend[backend],
            dependency=dependency,
        )
        ids = submit_farm(farm_dir, n_cases)

        farm_dirs.append(str(farm_dir))
        job_ids.extend(ids)
        n_cases_total += n_cases
        per_backend[backend] = {
            "farm_dir": str(farm_dir), "n_cases": n_cases, "job_ids": ids,
            "n_subdirs": len(by_backend[backend]),
            "dependency": dependency or "",
        }

    state = state_mod.init(run_dir, run_id=run_dir.name, max_rounds=args.max_rounds)
    state_mod.append_round(
        run_dir, state, round_num=1, farm_dirs=farm_dirs, job_ids=job_ids,
        n_cases=n_cases_total,
    )

    # afterany, not afterok, and for the same reason as everywhere else in
    # this chain: a metajob that hits its own walltime exits non-zero even
    # when it produced perfectly good statuses worth classifying, and
    # afterok would leave Stage C never scheduled and the run with no QA
    # report at all. --mail-type FAIL rather than MAIL_TYPE keeps this
    # identical to what bin/submit_pipeline.sh did when it owned this call.
    stage_c_job_id = ""
    if args.chain_stage_c:
        stage_c_job_id = submit_sbatch(
            STAGE_C_SCRIPT,
            ["--run-dir", str(run_dir), "--round", "1",
             "--max-rounds", str(args.max_rounds)],
            dependency_job_ids=job_ids,
            dependency_type="afterany",
            sbatch_overrides=[
                "-A", SLURM_ACCOUNT, "--mail-user", MAIL_USER,
                "--mail-type", "FAIL", "-t", RUNTIME_STAGE_C,
            ],
        )

    print(json.dumps({
        "farms": per_backend, "n_cases": n_cases_total, "job_ids": job_ids,
        "n_excluded_msa_failures": len(excluded),
        "stage_c_job_id": stage_c_job_id,
    }))


if __name__ == "__main__":
    main()
