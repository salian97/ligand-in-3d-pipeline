"""
Read/write helpers for <RUN_DIR>/orchestration_state.json, the append-only
record of every round of a pipeline run's Stage C retry loop.

Shared between orchestrate.py (which appends a round each time it runs) and
consolidate_and_qa.py (which reads the final state to build the QA report),
so both agree on the exact schema.

Schema:
{
  "run_id": str,
  "max_rounds": int,
  "terminal": bool,
  "final_status": str | null,   # "DONE" | "DONE_WITH_FAILURES" | "MAX_ROUNDS_REACHED"
  "permanent_fails": [          # accumulated across every round, never cleared
    {"pair_key": str, "drugbank_id": str, "uniprot_id": str,
     "status": str, "reason": str, "round": int}
  ],
  "rounds": [
    {"round": int, "farm_dirs": [str, ...], "job_ids": [str, ...],
     "n_cases": int, "oom_retry_subdirs": [str, ...],
     "counts": {"SUCCESS": int, "RETRY": int, "RETRY_BUMPED_MEMORY": int, "PERMANENT_FAIL": int}}
  ]
}
"""

import json
from pathlib import Path
from typing import Optional


def state_path(run_dir: Path) -> Path:
    return Path(run_dir) / "orchestration_state.json"


def load(run_dir: Path) -> dict:
    return json.loads(state_path(run_dir).read_text())


def init(run_dir: Path, *, run_id: str, max_rounds: int) -> dict:
    state = {
        "run_id": run_id,
        "max_rounds": max_rounds,
        "terminal": False,
        "final_status": None,
        "permanent_fails": [],
        "rounds": [],
    }
    save(run_dir, state)
    return state


def save(run_dir: Path, state: dict) -> None:
    state_path(run_dir).write_text(json.dumps(state, indent=2))


def append_round(
    run_dir: Path,
    state: dict,
    *,
    round_num: int,
    farm_dirs: list,
    job_ids: list,
    n_cases: int,
    oom_retry_subdirs: Optional[list] = None,
    counts: Optional[dict] = None,
) -> dict:
    state["rounds"].append({
        "round": round_num,
        "farm_dirs": [str(d) for d in farm_dirs],
        "job_ids": list(job_ids),
        "n_cases": n_cases,
        "oom_retry_subdirs": list(oom_retry_subdirs or []),
        "counts": counts or {},
    })
    save(run_dir, state)
    return state


def record_permanent_fails(run_dir: Path, state: dict, entries: list) -> dict:
    """entries: list of dicts with pair_key, drugbank_id, uniprot_id, status, reason, round."""
    state["permanent_fails"].extend(entries)
    save(run_dir, state)
    return state


def finalize(run_dir: Path, state: dict, *, final_status: str) -> dict:
    state["terminal"] = True
    state["final_status"] = final_status
    save(run_dir, state)
    return state
