"""
One-time migration: seed run_ledger.csv from the historical
03-06-2026-boltz2-run, so its already-settled (DrugBank ID, UniProt ID)
pairs are never recomputed by a new pipeline run.

The authoritative per-pair outcome for that run is
run_output/serag_errors_no_period-run-log.xlsx (produced by that run's own
generateRunLog.py): one row per pair with Status in {SUCCESS, FAILED} and
an Error Details free-text column. This is NOT the same file as the
top-level serag_errors.xlsx, which is an intermediate error list from one
resubmission round, not a final per-pair outcome -- verify against a real
run before assuming otherwise if this script is reused for a different
legacy run.

Does not move, copy, or delete any of the historical run's data (2.1GB
consolidated dir, 50GB results archive) -- SUCCESS rows just point their
cif_path at the existing, un-moved consolidated location.

Usage:
    python -m scripts.migrate_legacy_run \\
        --legacy-run-dir /project/6002707/Serag/envs/boltz/dr-wishart/drugbank-in-3d/03-06-2026-boltz2-run \\
        --run-log-xlsx run_output/serag_errors_no_period-run-log.xlsx \\
        --consolidated-dir 03-06-2026-boltz2-consolidated
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from config.cluster_settings import RUN_LEDGER_PATH
from drugbank_pipeline.run_ledger import RunLedger


def run(legacy_run_dir: Path, run_log_xlsx: str, consolidated_dir: str) -> None:
    legacy_run_dir = Path(legacy_run_dir)
    run_log_path = legacy_run_dir / run_log_xlsx
    consolidated_path = legacy_run_dir / consolidated_dir

    df = pd.read_excel(run_log_path)
    ledger = RunLedger(RUN_LEDGER_PATH)

    n_success = n_failed = n_already_present = 0
    for _, row in df.iterrows():
        drugbank_id = str(row["DrugBank ID"]).strip()
        uniprot_id = str(row["UniProt ID"]).strip()

        if ledger.get(drugbank_id, uniprot_id) is not None:
            n_already_present += 1
            continue

        if str(row["Status"]).strip().upper() == "SUCCESS":
            cif_path = consolidated_path / f"{drugbank_id}_{uniprot_id}.cif"
            ledger.set(
                drugbank_id, uniprot_id,
                status="SUCCESS",
                reason="",
                round="",
                cif_path=str(cif_path) if cif_path.is_file() else "",
                run_id="03-06-2026-boltz2-run",
            )
            n_success += 1
        else:
            ledger.set(
                drugbank_id, uniprot_id,
                status="PERMANENT_FAIL_HISTORICAL",
                reason=str(row.get("Error Details", "")),
                round="",
                cif_path="",
                run_id="03-06-2026-boltz2-run",
            )
            n_failed += 1

    ledger.save()
    print(
        f"Migrated {n_success} SUCCESS + {n_failed} PERMANENT_FAIL_HISTORICAL pairs "
        f"into {RUN_LEDGER_PATH} ({n_already_present} pairs already present were left untouched)."
    )
    print(
        "Pairs still needing a real rerun (never resolved after the historical run's "
        "manual resubmission rounds) can be found by taking the FAILED rows from "
        f"{run_log_path} and feeding them through bin/submit_pipeline.sh as a fresh CSV -- "
        "this script only records history, it doesn't resubmit anything."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--legacy-run-dir", required=True, type=Path)
    parser.add_argument("--run-log-xlsx", default="run_output/serag_errors_no_period-run-log.xlsx")
    parser.add_argument("--consolidated-dir", default="03-06-2026-boltz2-consolidated")
    args = parser.parse_args()
    run(args.legacy_run_dir, args.run_log_xlsx, args.consolidated_dir)


if __name__ == "__main__":
    sys.exit(main())
