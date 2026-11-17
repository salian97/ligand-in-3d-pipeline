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
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

from drugbank_pipeline.framework import farm_status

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
from drugbank_pipeline.schema import pairs_in_subdir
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
    falling back to default_status for any reason not listed there."""
    entries = []
    yaml_root = Path(run_dir) / "yamls"
    for case in cases:
        status = status_by_reason.get(case["reason"], default_status)
        for case_id in pairs_in_subdir(yaml_root, case["subdir"]):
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

    retry_subdirs = [c["subdir"] for c in buckets.get(Decision.RETRY.value, [])]
    retry_bumped_subdirs = [c["subdir"] for c in buckets.get(Decision.RETRY_BUMPED_MEMORY.value, [])]
    permanent_fail_cases = buckets.get(Decision.PERMANENT_FAIL.value, [])

    if permanent_fail_cases:
        entries = _permanent_fail_entries(
            run_dir, permanent_fail_cases,
            status_by_reason={"BAD_INPUT": "PERMANENT_FAIL_BAD_INPUT", "OOM": "PERMANENT_FAIL_OOM"},
            default_status="PERMANENT_FAIL_OTHER",
            round_num=round_num,
        )
        state_mod.record_permanent_fails(run_dir, state, entries)

    if not retry_subdirs and not retry_bumped_subdirs:
        final_status = "DONE_WITH_FAILURES" if state["permanent_fails"] else "DONE"
        state_mod.finalize(run_dir, state, final_status=final_status)
        submit_sbatch(
            STAGE_D_SCRIPT, ["--run-dir", str(run_dir)],
            sbatch_overrides=_COMMON_SBATCH_OVERRIDES + ["-t", RUNTIME_STAGE_D],
        )
        print(f"Round {round_num}: no cases left to retry. final_status={final_status}")
        return

    if round_num >= max_rounds:
        remaining_cases = (
            [c for c in buckets.get(Decision.RETRY.value, [])]
            + [c for c in buckets.get(Decision.RETRY_BUMPED_MEMORY.value, [])]
        )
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
              f"{len(retry_subdirs) + len(retry_bumped_subdirs)} cases relabeled PERMANENT_FAIL_MAX_ROUNDS.")
        return

    next_round = round_num + 1
    next_farm_dirs = []
    next_job_ids = []
    yaml_root = run_dir / "yamls"
    out_dir = run_dir / "boltz_output"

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
