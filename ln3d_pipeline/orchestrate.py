"""
Stage C driver: after a round's farm finishes, classify every case via
ln3d_pipeline.framework.farm_status + ln3d_pipeline.config.retry_policy,
and either submit Stage D (consolidation) or build the next retry round --
self-chaining another Stage C invocation as a SLURM dependency.

Invoked by slurm/stage_c_orchestrate.sh as:
    python -m ln3d_pipeline.orchestrate --run-dir <RUN_DIR> --round N --max-rounds M

This is the piece that replaces the old workflow's manual, notebook-driven
resubmission loop (~6 hand-run rounds in 03-06-2026-boltz2-run) with an
unattended, reason-code-aware retry policy, deliberately bypassing
META-Farm's own resubmit.run/autojob.run (which retries everything blindly
with the same resources and no round cap).
"""

import argparse
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from ln3d_pipeline.framework import farm_status
from ln3d_pipeline.framework.cleanup_batch_cache import already_consolidated_stems

from ln3d_pipeline.config.cluster_settings import (
    MAIL_TYPE,
    MAIL_USER,
    PROJECT_ROOT,
    RUNTIME_STAGE_C,
    RUNTIME_STAGE_D,
    SLURM_ACCOUNT,
)
from ln3d_pipeline.config.retry_policy import Decision, decide
from ln3d_pipeline import executors
from ln3d_pipeline import orchestration_state as state_mod
from ln3d_pipeline.connectors import PREDICTORS
from ln3d_pipeline.prepare_farm import (
    backend_output_dir,
    build_farm,
    docking_dependency,
    read_subdirectory_backends,
    submission_order,
)
from ln3d_pipeline.schema import pairs_in_subdir, parse_case_stem

STAGE_D_SCRIPT = PROJECT_ROOT / "slurm" / "stage_d_consolidate.sh"
STAGE_C_SCRIPT = PROJECT_ROOT / "slurm" / "stage_c_orchestrate.sh"

_COMMON_SBATCH_OVERRIDES = ["-A", SLURM_ACCOUNT, "--mail-user", MAIL_USER, "--mail-type", MAIL_TYPE]


def classify_farm(farm_dir: Path, previously_bumped_subdirs: set) -> Dict[str, List[dict]]:
    """
    Returns {decision_value: [{"subdir": ..., "reason": ...}, ...]} for every
    case in farm_dir, where subdir is the YAML-chunk subdirectory (table.dat's
    second column in batch mode) and reason is farm_status's raw reason code
    (kept alongside the decision so a PERMANENT_FAIL bucket entry can be
    correctly attributed to BAD_INPUT vs. OOM-exhausted-after-retry rather
    than assuming one or the other).
    """
    buckets: Dict[str, List[dict]] = defaultdict(list)
    for result in farm_status.summarize(str(farm_dir)):
        subdir = result.yaml_file  # table.dat's 2nd column; a subdir path in batch mode
        already_bumped = subdir in previously_bumped_subdirs
        decision = decide(result.reason, already_retried_with_bumped_memory=already_bumped)
        buckets[decision.value].append({"subdir": subdir, "reason": result.reason})
    return dict(buckets)


def consolidated_stems(state: dict) -> set:
    """Every case stem already written to a RESULTS CSV in any round so far.

    Reuses the framework's own definition of "consolidated" (the `case`
    column of RESULTS/results.*.csv) so this agrees exactly with what the
    per-batch cleanup sweep considers finished.
    """
    stems = set()
    for round_entry in state["rounds"]:
        for farm_dir in round_entry["farm_dirs"]:
            stems |= already_consolidated_stems(Path(farm_dir) / "RESULTS")
    return stems


def pending_yamls(subdir: str, done_stems: set, run_dir=None) -> List[Path]:
    """The cases in a chunk subdirectory that have not been consolidated yet.

    Pure lookup, no side effects, so a round that turns out to be the last
    one can ask what is outstanding without leaving directories behind.

    Falls back to case_manifest.csv when the directory holds no YAMLs,
    because a run that materialises its inputs per batch has none to list --
    and listing would then answer "nothing is outstanding" for every failed
    batch, quietly turning the whole retry loop into a no-op. The returned
    paths are where those cases *would* live; callers use their names.
    """
    on_disk = [y for y in sorted(Path(subdir).glob("*.yaml")) if y.stem not in done_stems]
    if on_disk or run_dir is None:
        return on_disk

    from ln3d_pipeline.materialize import MaterializeError, case_stems

    if any(Path(subdir).glob("*.yaml")):
        return []  # the directory is populated and everything in it is done
    try:
        stems = case_stems(run_dir, Path(subdir).name)
    except MaterializeError:
        return []  # no manifest: an older run, whose YAMLs really are absent
    return [Path(subdir) / f"{stem}.yaml" for stem in sorted(stems)
            if stem not in done_stems]


def materialize_retry_subdir(subdir: str, retry_root: Path, remaining: List[Path],
                             run_dir=None) -> str:
    """
    Copy the outstanding cases of a YAML-chunk subdirectory into a fresh
    directory for the next round to run, and return its path.

    Retrying the original directory does not work. Consolidation deletes a
    finished case's affinity JSON, its pre_affinity npz and its
    processed/records entry, but keeps predictions/<stem>/ for the .cif. On
    a re-run boltz rebuilds its manifest from processed/records (see
    process_inputs in boltz/main.py), so a finished case with no record is
    re-processed and lands back in the manifest; filter_inputs_structure
    then skips its structure because predictions/<stem>/ exists, but
    filter_inputs_affinity keeps it because its affinity JSON is gone. The
    affinity pass then opens the deleted pre_affinity npz in load_input
    (boltz/data/module/inferencev2.py), outside any exception handler, and
    the whole batch dies -- taking the cases that genuinely still needed
    running with it, every round, until max_rounds.

    Removing those YAMLs from the input directory cuts the chain at the
    start: no YAML, no re-processing, no manifest entry, no affinity retry.

    The copy keeps the directory's basename, because single_case.sh derives
    both --subdir-name and boltz's own boltz_results_<name> output tree from
    it, so results continue to land where consolidation already looks. The
    `msa:` references inside each YAML are absolute (patch_msa_references
    resolves them against an absolute run_dir), so they survive the copy.
    """
    dest = Path(retry_root) / Path(subdir).name
    dest.mkdir(parents=True, exist_ok=True)

    absent = [y for y in remaining if not y.is_file()]
    if absent and run_dir is not None:
        # A run that materialises its inputs per batch has nothing to copy,
        # so the outstanding cases are rebuilt here instead -- restricted to
        # exactly those, which is the whole point of this function. They are
        # written to shared storage rather than node-local: a retry round is
        # a small fraction of a run by definition, and keeping these as real
        # files means the retry farm needs no special handling and the
        # filtering above stays the single, verified mechanism.
        from ln3d_pipeline.materialize import materialize_subdir

        materialize_subdir(
            run_dir, Path(subdir).name, Path(retry_root),
            only_stems=[y.stem for y in remaining],
        )
        return str(dest)

    for yaml_file in remaining:
        shutil.copy2(yaml_file, dest / yaml_file.name)
    return str(dest)


def outstanding_cases(cases: List[dict], done_stems: set, run_dir=None) -> List[dict]:
    """Drop retry cases with nothing left to run (their batch failed, but only
    after every case in it had finished and been recorded), and attach the
    outstanding YAML list to the rest.

    `run_dir` lets the lookup fall back to the case manifest for a run whose
    YAMLs are materialised per batch; without it such a run reports every
    failed batch as having nothing outstanding and never retries anything.
    """
    outstanding = []
    for case in cases:
        remaining = pending_yamls(case["subdir"], done_stems, run_dir=run_dir)
        if remaining:
            outstanding.append({**case, "pending": remaining})
    return outstanding


def _permanent_fail_entries(
    run_dir: Path,
    cases: List[dict],
    *,
    status_by_reason: Dict[str, str],
    default_status: str,
    round_num: int,
) -> List[dict]:
    """Turn a list of {"subdir", "reason"} dicts into run_ledger-shaped
    entries by reading each subdirectory's YAML filenames back into
    (DrugBank ID, UniProt ID) pairs via schema.parse_case_stem. status is
    chosen per-case from its farm_status reason via status_by_reason,
    falling back to default_status for any reason not listed there.

    A case carrying a "pending" list (one that went through
    outstanding_cases) reports only those, since a batch can fail after
    some of its cases have already finished and been consolidated, and
    those are successes rather than failures of this round."""
    entries = []
    yaml_root = Path(run_dir) / "yamls"
    for case in cases:
        status = status_by_reason.get(case["reason"], default_status)
        if "pending" in case:
            case_ids = [c for c in (parse_case_stem(y.stem) for y in case["pending"]) if c]
        else:
            case_ids = pairs_in_subdir(yaml_root, case["subdir"])
        for case_id in case_ids:
            entries.append({
                "pair_key": f"{case_id.ligand_id}_{case_id.target_id}",
                "ligand_id": case_id.ligand_id,
                "target_id": case_id.target_id,
                "status": status,
                "reason": case["reason"],
                "round": round_num,
            })
    return entries


def backend_of(backends: Dict[str, str], subdir: str, run_dir: Path) -> str:
    """The backend a batch belongs to, given subdirectory_key.csv as read by
    prepare_farm.read_subdirectory_backends.

    By the batch's code, which a retry copy keeps as its directory name
    (materialize_retry_subdir), so this answers the same for round 1's
    yamls/<code> and for round N's retry_yamls/<code>. A code the key does
    not list is an error rather than a guess: guessing Boltz-2 is exactly
    the bug this exists to close.
    """
    code = Path(subdir).name
    if code not in backends:
        raise RuntimeError(
            f"batch {code} ({subdir}) is not in {Path(run_dir) / 'subdirectory_key.csv'}, "
            f"so there is no telling which backend should retry it."
        )
    return backends[code]


def run(run_dir: Path, round_num: int, max_rounds: int) -> None:
    run_dir = Path(run_dir)
    state = state_mod.load(run_dir)
    # The run's own executor, recorded by Stage B -- never the setting,
    # which may have changed since, and never `auto`, which may resolve
    # differently on the node this job landed on.
    executor = executors.get(state_mod.executor_name(state))

    round_entry = state["rounds"][round_num - 1]
    farm_dirs = round_entry["farm_dirs"]
    previously_bumped = set(round_entry.get("oom_retry_subdirs", []))

    buckets: Dict[str, List[dict]] = defaultdict(list)
    for farm_dir in farm_dirs:
        for decision_value, cases in classify_farm(Path(farm_dir), previously_bumped).items():
            buckets[decision_value].extend(cases)

    counts = {d.value: len(buckets.get(d.value, [])) for d in Decision}
    round_entry["counts"] = counts
    state_mod.save(run_dir, state)

    # A retry only ever re-runs the cases still outstanding -- see
    # materialize_retry_subdir for why re-running a subdirectory whose
    # finished cases were already consolidated kills the batch outright.
    done_stems = consolidated_stems(state)
    retry_cases = outstanding_cases(
        buckets.get(Decision.RETRY.value, []), done_stems, run_dir=run_dir
    )
    retry_bumped_cases = outstanding_cases(
        buckets.get(Decision.RETRY_BUMPED_MEMORY.value, []), done_stems, run_dir=run_dir
    )
    permanent_fail_cases = buckets.get(Decision.PERMANENT_FAIL.value, [])

    if permanent_fail_cases:
        entries = _permanent_fail_entries(
            run_dir, permanent_fail_cases,
            status_by_reason={"BAD_INPUT": "PERMANENT_FAIL_BAD_INPUT", "OOM": "PERMANENT_FAIL_OOM"},
            default_status="PERMANENT_FAIL_OTHER",
            round_num=round_num,
        )
        state_mod.record_permanent_fails(run_dir, state, entries)

    if not retry_cases and not retry_bumped_cases:
        final_status = "DONE_WITH_FAILURES" if state["permanent_fails"] else "DONE"
        state_mod.finalize(run_dir, state, final_status=final_status)
        print(f"Round {round_num}: no cases left to retry. final_status={final_status}")
        executor.chain(
            STAGE_D_SCRIPT, ["--run-dir", str(run_dir)],
            sbatch_overrides=_COMMON_SBATCH_OVERRIDES + ["-t", RUNTIME_STAGE_D],
        )
        return

    if round_num >= max_rounds:
        remaining_cases = retry_cases + retry_bumped_cases
        entries = _permanent_fail_entries(
            run_dir, remaining_cases,
            status_by_reason={},
            default_status="PERMANENT_FAIL_MAX_ROUNDS",
            round_num=round_num,
        )
        state_mod.record_permanent_fails(run_dir, state, entries)
        state_mod.finalize(run_dir, state, final_status="MAX_ROUNDS_REACHED")
        print(f"Round {round_num}: max_rounds ({max_rounds}) reached, "
              f"{len(retry_cases) + len(retry_bumped_cases)} cases relabeled PERMANENT_FAIL_MAX_ROUNDS.")
        executor.chain(
            STAGE_D_SCRIPT, ["--run-dir", str(run_dir)],
            sbatch_overrides=_COMMON_SBATCH_OVERRIDES + ["-t", RUNTIME_STAGE_D],
        )
        return

    next_round = round_num + 1
    retry_root = run_dir / f"round_{next_round}" / "retry_yamls"
    next_farm_dirs = []
    next_job_ids = []
    yaml_root = run_dir / "yamls"

    # Each retried batch goes back to the backend it came from. This used to
    # build every retry round as a Boltz-2 farm, writing into boltz_output,
    # so a HADDOCK3 or AlphaFold2 batch killed by walltime was re-run in
    # round 2 by `boltz predict` -- and for a protein complex AlphaFold2 was
    # routed, that "retry" could well succeed and be reported as SUCCESS for
    # a structure made by the wrong model. subdirectory_key.csv is the same
    # authority Stage B split round 1 by, so the two cannot disagree.
    backends = read_subdirectory_backends(run_dir)
    groups: Dict[tuple, List[str]] = defaultdict(list)
    for cases, bumped in ((retry_cases, False), (retry_bumped_cases, True)):
        for case in cases:
            backend = backend_of(backends, case["subdir"], run_dir)
            groups[(backend, bumped)].append(materialize_retry_subdir(
                case["subdir"], retry_root, case["pending"], run_dir=run_dir))
    retry_subdirs = [s for (_, bumped), subs in groups.items() if not bumped for s in subs]
    retry_bumped_subdirs = [s for (_, bumped), subs in groups.items() if bumped for s in subs]

    # Structure producers first and docking held behind them, by the same
    # rule Stage B used for round 1.
    #
    # materialize_inputs=False on every retry farm, always. The directories
    # above already hold exactly the outstanding cases; a runner that rebuilt
    # its batch from the manifest would put the finished ones back and walk
    # straight into the affinity crash that filtering exists to prevent.
    structure_job_ids: List[str] = []
    for backend in sorted({b for b, _ in groups}, key=submission_order):
        predictor = PREDICTORS[backend]
        dependency = docking_dependency(predictor, structure_job_ids)
        for bumped, suffix in ((False, "standard"), (True, "oom_retry")):
            subdirs = groups.get((backend, bumped))
            if not subdirs:
                continue
            farm_dir = run_dir / f"round_{next_round}" / f"{predictor.farm_prefix}_{suffix}"
            n_cases = build_farm(
                farm_dir, yaml_root, backend_output_dir(run_dir, backend),
                predictor=predictor, executor=executor, subdir_names=subdirs,
                mem=predictor.oom_retry_mem() if bumped else None,
                dependency=dependency, materialize_inputs=False,
            )
            ids = executor.submit(farm_dir, n_cases)
            next_job_ids.extend(ids)
            next_farm_dirs.append(str(farm_dir))
            if predictor.produces_structures_for_docking:
                structure_job_ids.extend(ids)

    state_mod.append_round(
        run_dir, state,
        round_num=next_round,
        farm_dirs=next_farm_dirs,
        job_ids=next_job_ids,
        n_cases=len(retry_subdirs) + len(retry_bumped_subdirs),
        oom_retry_subdirs=retry_bumped_subdirs,
    )

    print(f"Round {round_num}: {len(retry_subdirs)} standard retries, "
          f"{len(retry_bumped_subdirs)} OOM-bumped-memory retries submitted as round {next_round}.")
    executor.chain(
        STAGE_C_SCRIPT,
        ["--run-dir", str(run_dir), "--round", str(next_round), "--max-rounds", str(max_rounds)],
        after=next_job_ids,
        sbatch_overrides=_COMMON_SBATCH_OVERRIDES + ["-t", RUNTIME_STAGE_C],
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--round", required=True, type=int)
    parser.add_argument("--max-rounds", required=True, type=int)
    # argv for an executor with no scheduler, which calls this in-process.
    args = parser.parse_args(argv)
    run(args.run_dir, args.round, args.max_rounds)


if __name__ == "__main__":
    sys.exit(main())
