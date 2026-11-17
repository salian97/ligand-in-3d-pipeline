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

from drugbank_pipeline.framework.meta_farm_integration import MetaFarmIntegration

from config.cluster_settings import (
    CPUS_PER_TASK,
    GPU_SPEC,
    MAIL_TYPE,
    MAIL_USER,
    MEM_PER_TASK,
    MODULES,
    QUOTA_GUARD_THRESHOLD_PCT,
    RUNTIME_FARM_JOB,
    SLURM_ACCOUNT,
    VENV_PATH,
)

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


def write_job_script(path: Path, *, runtime: str = RUNTIME_FARM_JOB, mem: str = MEM_PER_TASK) -> None:
    """
    Write job_script.sh with the full SBATCH/module/venv setup this pipeline
    needs. Deliberately not built on
    MetaFarmIntegration.create_sample_job_script, which only generates the
    generic task.run boilerplate with no concept of GPU requests, modules,
    or a project venv — those were hand-added in every script in the old
    03-06-2026-boltz2-run and are centralized here instead.
    """
    module_lines = "".join(f"module load {m}\n" for m in MODULES)
    content = f"""#!/bin/bash
#SBATCH -A {SLURM_ACCOUNT}
#SBATCH -t {runtime}
#SBATCH --gpus-per-node={GPU_SPEC}
#SBATCH --cpus-per-task={CPUS_PER_TASK}
#SBATCH --mem={mem}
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
    subdir_names: Optional[List[str]] = None,
    mem: str = MEM_PER_TASK,
) -> int:
    """
    Build a complete boltz2_farm/ directory (table.dat, single_case.sh,
    job_script.sh, config.h) for the given YAML-chunk subdirectories under
    yaml_root (all of them, if subdir_names is None).

    Returns the number of cases in the farm.
    """
    farm_dir = Path(farm_dir)
    n_cases = write_table_dat(farm_dir, yaml_root, subdir_names)

    MetaFarmIntegration.create_batch_case_script(
        output_path=str(farm_dir / "single_case.sh"),
        out_dir=str(out_dir),
        boltz_extra_args="",  # YAMLs already carry precomputed msa: references (Mode 2)
        quota_guard_threshold_pct=QUOTA_GUARD_THRESHOLD_PCT,
    )
    write_job_script(farm_dir / "job_script.sh", mem=mem)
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
    """subdir_code -> uniprot_id, from BoltzYAMLGenerator's subdirectory_key.csv."""
    mapping = {}
    with open(Path(run_dir) / "subdirectory_key.csv", newline="") as f:
        for row in csv.DictReader(f):
            mapping[row["subdir_code"]] = row["uniprot_id"]
    return mapping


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
    protein's MSA failed to precompute (drugbank_pipeline.framework.precompute_msas
    already retried each one with backoff before giving up). These cases
    would otherwise silently run with no MSA at all and no
    --use_msa_server fallback (this pipeline runs Mode 2 exclusively), so
    they're excluded up front rather than submitted to fail unpredictably.

    Writes run_dir/msa_excluded_subdirs.csv (subdir_code, uniprot_id) so
    Stage D can attribute these to a FAILED_MSA_PRECOMPUTE status per pair.
    """
    run_dir = Path(run_dir)
    subdir_to_uniprot = _read_subdirectory_key(run_dir)
    failed_uids = _read_msa_failure_uids(run_dir)
    excluded = sorted(subdir for subdir, uid in subdir_to_uniprot.items() if uid in failed_uids)

    with open(run_dir / "msa_excluded_subdirs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["subdir_code", "uniprot_id"])
        for subdir in excluded:
            writer.writerow([subdir, subdir_to_uniprot[subdir]])
    return excluded


def main() -> None:
    """
    CLI entry point for building and submitting round 1's farm and
    initializing orchestration_state.json. Invoked from
    bin/submit_pipeline.sh once MSA precompute + patch have already run
    against run_dir (both from the login node, since compute nodes have no
    internet):

        python -m drugbank_pipeline.prepare_farm --run-dir <RUN_DIR> --max-rounds <N>
    """
    from drugbank_pipeline import orchestration_state as state_mod

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--max-rounds", required=True, type=int)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    yaml_root = run_dir / "yamls"
    out_dir = run_dir / "boltz_output"

    excluded = set(gate_msa_failures(run_dir))
    all_subdirs = sorted(p.name for p in yaml_root.iterdir() if p.is_dir())
    included = [s for s in all_subdirs if s not in excluded]

    farm_dir = run_dir / "round_1" / "boltz2_farm"
    n_cases = build_farm(farm_dir, yaml_root, out_dir, subdir_names=included, mem=MEM_PER_TASK)
    job_ids = submit_farm(farm_dir, n_cases)

    state = state_mod.init(run_dir, run_id=run_dir.name, max_rounds=args.max_rounds)
    state_mod.append_round(
        run_dir, state, round_num=1, farm_dirs=[str(farm_dir)], job_ids=job_ids, n_cases=n_cases,
    )

    print(json.dumps({
        "farm_dir": str(farm_dir), "n_cases": n_cases, "job_ids": job_ids,
        "n_excluded_msa_failures": len(excluded),
    }))


if __name__ == "__main__":
    main()
