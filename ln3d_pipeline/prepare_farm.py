"""
Stage B driver (also reused by Stage C to build each retry round): build a
farm directory in batch mode (one case = one YAML-chunk subdirectory) for a
given set of cases, and submit it.

A farm is built in two halves that vary independently. The predictor
writes `table.dat`'s runner, `single_case.sh` -- what happens to each case.
The executor (`ln3d_pipeline.executors`) writes whatever launches the
cases -- META-Farm's `job_script.sh` and `config.h`, a Slurm array script,
or nothing at all for a process pool -- and then submits them.
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

from ln3d_pipeline import executors
from ln3d_pipeline.connectors import PREDICTORS
from ln3d_pipeline.framework.msa_handler import msa_key
from ln3d_pipeline.framework.patch_msa_references import protein_sequence_lines

from ln3d_pipeline.config.cluster_settings import (
    MAIL_USER,
    MATERIALIZE_INPUTS,
    OUTPUT_FORMAT,
    PROJECT_ROOT,
    QUOTA_GUARD_THRESHOLD_PCT,
    RUNTIME_STAGE_C,
    SLURM_ACCOUNT,
)

STAGE_C_SCRIPT = PROJECT_ROOT / "slurm" / "stage_c_orchestrate.sh"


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


def build_farm(
    farm_dir: Path,
    yaml_root: Path,
    out_dir: Path,
    *,
    predictor=None,
    executor=None,
    subdir_names: Optional[List[str]] = None,
    mem: Optional[str] = None,
    dependency: Optional[str] = None,
    output_format: Optional[str] = None,
    materialize_inputs: Optional[bool] = None,
) -> int:
    """
    Build a complete farm directory -- table.dat and single_case.sh, plus
    whatever the executor launches them with -- for the given YAML-chunk
    subdirectories under yaml_root (all of them, if subdir_names is None).

    `predictor` is the backend this farm runs; it supplies the resources
    and the runner script. Defaults to Boltz-2 so existing callers and tests
    keep working unchanged.

    `executor` is how the cases will be run; it writes its own launcher.
    Defaults to META-Farm, which is what every farm was before executors
    existed. Stage B and Stage C always pass the run's own.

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
    if executor is None:
        executor = executors.get("metafarm")
    executor.prepare(farm_dir, resources, dependency=dependency)
    return n_cases


def submission_order(backend: str):
    """Sort key putting every structure-producing backend before any
    backend that docks their output.

    Order matters, and not for tidiness. HADDOCK3 docks *coordinates*, which
    a GPU folding farm produces and a CPU docking farm cannot produce for
    itself. So every structure-producing backend is built and submitted
    first, and the docking farm is held behind their jobs. Stage B and every
    retry round Stage C builds use this same key.

    `sorted` alone happened to put "boltz" before "haddock3", which is luck
    rather than a guarantee: "alphafold2" sorts first and a backend named
    "aardvark3" would break it. The order is stated here instead.
    """
    return (1 if PREDICTORS[backend].produces_structures_for_docking is False else 0, backend)


def docking_dependency(predictor, structure_job_ids: List[str]) -> Optional[str]:
    """The dependency holding a docking farm behind the farms submitted
    before it, or None for a farm that produces structures itself.

    afterok, not afterany: docking against structures that were never
    written is not a degraded run, it is a meaningless one. None when no
    structure farm was submitted ahead of it -- a retry round that re-runs
    only docking cases docks the structures earlier rounds already wrote.
    """
    if predictor.produces_structures_for_docking is False and structure_job_ids:
        return "afterok:" + ":".join(structure_job_ids)
    return None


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


def _subdir_msa_keys(run_dir: Path) -> Dict[str, set]:
    """subdir_code -> the msa_key of every protein chain in its cases.

    Read from the YAMLs themselves, the same way the patcher reads them, so
    the gate and the patcher cannot disagree about which alignment a chain
    needs. A case may hold more than one protein chain -- a protein-protein
    complex has one for its target and another for its ligand -- and both
    must be checked.

    Empty for a run built with --materialize-inputs, which has no YAMLs to
    read: those cases resolve their own MSAs when the batch builds them.
    """
    keys: Dict[str, set] = {}
    yaml_root = Path(run_dir) / "yamls"
    if not yaml_root.is_dir():
        return keys

    for subdir in sorted(p for p in yaml_root.iterdir() if p.is_dir()):
        found = set()
        for yaml_file in sorted(subdir.glob("*.yaml")) + sorted(subdir.glob("*.yml")):
            lines = yaml_file.read_text().splitlines(keepends=True)
            for _, _, sequence in protein_sequence_lines(lines):
                found.add(msa_key(sequence))
        keys[subdir.name] = found
    return keys


def gate_msa_failures(run_dir: Path) -> List[str]:
    """
    Return the subdirectory names to EXCLUDE from round 1 because their
    protein's MSA failed to precompute (ln3d_pipeline.framework.precompute_msas
    already retried each one with backoff before giving up). These cases
    would otherwise silently run with no MSA at all and no
    --use_msa_server fallback (this pipeline runs Mode 2 exclusively), so
    they're excluded up front rather than submitted to fail unpredictably.

    Matched on **msa_key**, the hash of the chain's own sequence, because
    that is what the failure log records. Matching on the subdirectory's
    target id instead compared two disjoint namespaces -- a UniProt
    accession against a sequence hash -- so the gate excluded nothing, ever,
    and every case with a failed alignment was folded anyway. A target id
    could not work in any case: it names one chain, and a protein ligand has
    no entry in that column at all.

    Writes run_dir/msa_excluded_subdirs.csv (subdir_code, target_id) so
    Stage D can attribute these to a FAILED_MSA_PRECOMPUTE status per pair.
    """
    run_dir = Path(run_dir)
    subdir_to_uniprot = _read_subdirectory_key(run_dir)
    failed_uids = _read_msa_failure_uids(run_dir)
    subdir_keys = _subdir_msa_keys(run_dir)
    excluded = sorted(
        subdir for subdir, keys in subdir_keys.items()
        if keys & failed_uids
    )

    with open(run_dir / "msa_excluded_subdirs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["subdir_code", "target_id"])
        for subdir in excluded:
            # .get: a subdirectory with YAMLs but no key-file row would
            # otherwise take the whole stage down over a reporting column.
            writer.writerow([subdir, subdir_to_uniprot.get(subdir, "")])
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

    # Resolved once, here, and recorded with the run: every retry round
    # reads it back from orchestration_state.json instead of resolving
    # again, so a run cannot change executor halfway through.
    try:
        executor = executors.resolve()
    except executors.ExecutorError as exc:
        raise SystemExit(str(exc))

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

    # With no scheduler, submitting round 1 *is* running it, which can take
    # hours; the state file has to exist meanwhile or bin/query_run_status.sh
    # reports the run as UNKNOWN for all of them. With a scheduler it is
    # written after submission, as it always was, so a submission that fails
    # leaves no state claiming the run is under way.
    state = None
    if not executor.has_scheduler:
        state = state_mod.init(run_dir, run_id=run_dir.name,
                               max_rounds=args.max_rounds, executor=executor.name)

    for backend in sorted(by_backend, key=submission_order):
        predictor = PREDICTORS[backend]
        farm_dir = run_dir / "round_1" / predictor.farm_prefix
        dependency = docking_dependency(predictor, job_ids)
        n_cases = build_farm(
            farm_dir, yaml_root, backend_output_dir(run_dir, backend),
            predictor=predictor, executor=executor,
            subdir_names=by_backend[backend], dependency=dependency,
        )
        ids = executor.submit(farm_dir, n_cases)

        farm_dirs.append(str(farm_dir))
        job_ids.extend(ids)
        n_cases_total += n_cases
        per_backend[backend] = {
            "farm_dir": str(farm_dir), "n_cases": n_cases, "job_ids": ids,
            "n_subdirs": len(by_backend[backend]),
            "dependency": dependency or "",
        }

    if state is None:
        state = state_mod.init(run_dir, run_id=run_dir.name,
                               max_rounds=args.max_rounds, executor=executor.name)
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
        stage_c_job_id = executor.chain(
            STAGE_C_SCRIPT,
            ["--run-dir", str(run_dir), "--round", "1",
             "--max-rounds", str(args.max_rounds)],
            after=job_ids,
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
        "executor": executor.name,
    }))


if __name__ == "__main__":
    main()
