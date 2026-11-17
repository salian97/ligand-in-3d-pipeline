"""
Stage C driver: after a round's farm finishes, classify every case via
drugbank_pipeline.framework.farm_status + config.retry_policy, and either submit
Stage D (consolidation) or build and submit the next retry round --
self-chaining another Stage C invocation as a SLURM dependency.

Invoked by slurm/stage_c_orchestrate.sh as:
    python -m drugbank_pipeline.orchestrate --run-dir <RUN_DIR> --round N --max-rounds M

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

from drugbank_pipeline.framework import farm_status
from drugbank_pipeline.framework.cleanup_batch_cache import already_consolidated_stems

from config.cluster_settings import (
    MAIL_TYPE,
    MAIL_USER,
    MEM_PER_TASK,
    MEM_PER_TASK_OOM_RETRY,
    PROJECT_ROOT,
    RUNTIME_STAGE_C,
    RUNTIME_STAGE_D,
    SLURM_ACCOUNT,
)
from config.retry_policy import Decision, decide
from drugbank_pipeline import orchestration_state as state_mod
from drugbank_pipeline.prepare_farm import build_farm, submit_farm
from drugbank_pipeline.schema import pairs_in_subdir, parse_case_stem
from drugbank_pipeline.slurm_utils import submit_sbatch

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


def pending_yamls(subdir: str, done_stems: set) -> List[Path]:
    """The YAML files in a chunk subdirectory that have not been consolidated
    yet. Pure lookup, no side effects, so a round that turns out to be the
    last one can ask what is outstanding without leaving directories behind."""
    return [y for y in sorted(Path(subdir).glob("*.yaml")) if y.stem not in done_stems]


def materialize_retry_subdir(subdir: str, retry_root: Path, remaining: List[Path]) -> str:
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
    for yaml_file in remaining:
        shutil.copy2(yaml_file, dest / yaml_file.name)
    return str(dest)


def outstanding_cases(cases: List[dict], done_stems: set) -> List[dict]:
    """Drop retry cases with nothing left to run (their batch failed, but only
    after every case in it had finished and been recorded), and attach the
    outstanding YAML list to the rest."""
    outstanding = []
    for case in cases:
        remaining = pending_yamls(case["subdir"], done_stems)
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
                "pair_key": f"{case_id.drugbank_id}_{case_id.uniprot_id}",
                "drugbank_id": case_id.drugbank_id,
                "uniprot_id": case_id.uniprot_id,
                "status": status,
                "reason": case["reason"],
                "round": round_num,
            })
    return entries


def run(run_dir: Path, round_num: int, max_rounds: int) -> None:
    run_dir = Path(run_dir)
    state = state_mod.load(run_dir)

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
    retry_cases = outstanding_cases(buckets.get(Decision.RETRY.value, []), done_stems)
    retry_bumped_cases = outstanding_cases(
        buckets.get(Decision.RETRY_BUMPED_MEMORY.value, []), done_stems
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
        submit_sbatch(
            STAGE_D_SCRIPT, ["--run-dir", str(run_dir)],
            sbatch_overrides=_COMMON_SBATCH_OVERRIDES + ["-t", RUNTIME_STAGE_D],
        )
        print(f"Round {round_num}: no cases left to retry. final_status={final_status}")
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
        submit_sbatch(
            STAGE_D_SCRIPT, ["--run-dir", str(run_dir)],
            sbatch_overrides=_COMMON_SBATCH_OVERRIDES + ["-t", RUNTIME_STAGE_D],
        )
        print(f"Round {round_num}: max_rounds ({max_rounds}) reached, "
              f"{len(retry_cases) + len(retry_bumped_cases)} cases relabeled PERMANENT_FAIL_MAX_ROUNDS.")
        return

    next_round = round_num + 1
    retry_root = run_dir / f"round_{next_round}" / "retry_yamls"
    next_farm_dirs = []
    next_job_ids = []
    yaml_root = run_dir / "yamls"
    out_dir = run_dir / "boltz_output"

    retry_subdirs = [
        materialize_retry_subdir(c["subdir"], retry_root, c["pending"]) for c in retry_cases
    ]
    retry_bumped_subdirs = [
        materialize_retry_subdir(c["subdir"], retry_root, c["pending"]) for c in retry_bumped_cases
    ]

    if retry_subdirs:
        farm_dir = run_dir / f"round_{next_round}" / "boltz2_farm_standard"
        n_cases = build_farm(farm_dir, yaml_root, out_dir, subdir_names=retry_subdirs, mem=MEM_PER_TASK)
        next_job_ids.extend(submit_farm(farm_dir, n_cases))
        next_farm_dirs.append(str(farm_dir))

    if retry_bumped_subdirs:
        farm_dir = run_dir / f"round_{next_round}" / "boltz2_farm_oom_retry"
        n_cases = build_farm(
            farm_dir, yaml_root, out_dir, subdir_names=retry_bumped_subdirs, mem=MEM_PER_TASK_OOM_RETRY
        )
        next_job_ids.extend(submit_farm(farm_dir, n_cases))
        next_farm_dirs.append(str(farm_dir))

    state_mod.append_round(
        run_dir, state,
        round_num=next_round,
        farm_dirs=next_farm_dirs,
        job_ids=next_job_ids,
        n_cases=len(retry_subdirs) + len(retry_bumped_subdirs),
        oom_retry_subdirs=retry_bumped_subdirs,
    )

    submit_sbatch(
        STAGE_C_SCRIPT,
        ["--run-dir", str(run_dir), "--round", str(next_round), "--max-rounds", str(max_rounds)],
        dependency_job_ids=next_job_ids,
        sbatch_overrides=_COMMON_SBATCH_OVERRIDES + ["-t", RUNTIME_STAGE_C],
    )
    print(f"Round {round_num}: {len(retry_subdirs)} standard retries, "
          f"{len(retry_bumped_subdirs)} OOM-bumped-memory retries submitted as round {next_round}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--round", required=True, type=int)
    parser.add_argument("--max-rounds", required=True, type=int)
    args = parser.parse_args()
    run(args.run_dir, args.round, args.max_rounds)


if __name__ == "__main__":
    sys.exit(main())
