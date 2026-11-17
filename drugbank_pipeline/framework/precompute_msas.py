"""
Precompute MSAs for every unique protein in a generated Boltz-2 YAML batch.

The combinatorial YAML generator groups YAML files by protein (see
subdirectory_key.csv, written alongside the yamls/ directory), so the number
of distinct proteins needing an MSA is far smaller than the number of YAML
files (one MSA covers every ligand paired with that protein). This script
computes each protein's MSA once via boltz's own MSA-server client and
writes it to a shared cache directory as <uniprot_id>.csv, which downstream
YAML patching (see patch_msa_references) then points every matching case at.

Must be run somewhere with internet access (a login node, not a compute
node), since it calls out to the MSA server directly.

Usage:
    python -m drugbank_pipeline.framework.precompute_msas /path/to/run_dir --workers 8
"""

import argparse
import csv
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Tuple

import yaml as pyyaml


def load_unique_proteins(subdirectory_key_csv: Path) -> Dict[str, str]:
    """Return {uniprot_id: one representative subdir_code} from subdirectory_key.csv."""
    reps: Dict[str, str] = {}
    with open(subdirectory_key_csv) as f:
        for row in csv.DictReader(f):
            uid = row["uniprot_id"]
            if uid not in reps:
                reps[uid] = row["subdir_code"]
    return reps


def get_representative_sequence(yaml_dir: Path, subdir_code: str) -> str:
    subdir = yaml_dir / subdir_code
    yaml_file = next(subdir.glob("*.yaml"))
    with open(yaml_file) as f:
        data = pyyaml.safe_load(f)
    for entry in data["sequences"]:
        if "protein" in entry:
            return entry["protein"]["sequence"]
    raise ValueError(f"No protein sequence found in {yaml_file}")


def process_one(
    uid: str,
    subdir_code: str,
    yaml_dir: Path,
    msa_dir: Path,
    msa_server_url: str,
    retries: int,
) -> Tuple[str, str]:
    from boltz.main import compute_msa  # imported lazily so --help works without the venv

    out_csv = msa_dir / f"{uid}.csv"
    if out_csv.exists():
        return uid, "skipped(exists)"

    seq = get_representative_sequence(yaml_dir, subdir_code)

    last_err = "unknown error"
    for attempt in range(retries):
        # run_mmseqs2 caches its per-job tmp/result dirs by target_id (e.g.
        # "<uid>_paired_tmp", "<uid>_unpaired_tmp_env"). If a previous attempt
        # died after the job expired server-side but before/while writing that
        # cache, every retry silently reuses the same stale (sometimes just a
        # cached 404) result instead of submitting a fresh job - so a retry
        # would otherwise fail identically forever. Clear it before each try.
        for stale_dir in msa_dir.glob(f"{uid}_*tmp*"):
            shutil.rmtree(stale_dir, ignore_errors=True)

        try:
            compute_msa(
                data={uid: seq},
                target_id=uid,
                msa_dir=msa_dir,
                msa_server_url=msa_server_url,
                msa_pairing_strategy="greedy",
            )
            if out_csv.exists():
                return uid, "ok"
            last_err = "compute_msa returned without producing the expected csv"
        except Exception as e:  # noqa: BLE001 - want to retry on anything and keep going
            last_err = f"{type(e).__name__}: {e}"
        time.sleep(5 * (attempt + 1))

    return uid, f"FAILED: {last_err}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Run directory containing yamls/ and subdirectory_key.csv")
    parser.add_argument("--msa-dir", default=None, help="Where to write <uniprot_id>.csv MSA files (default: <run_dir>/msa_cache)")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent MSA-server requests (default: 8)")
    parser.add_argument("--retries", type=int, default=3, help="Retries per protein on failure (default: 3)")
    parser.add_argument("--msa-server-url", default="https://api.colabfold.com")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    yaml_dir = run_dir / "yamls"
    key_csv = run_dir / "subdirectory_key.csv"
    msa_dir = Path(args.msa_dir) if args.msa_dir else run_dir / "msa_cache"
    msa_dir.mkdir(parents=True, exist_ok=True)
    fail_log = run_dir / "msa_precompute_failures.log"

    reps = load_unique_proteins(key_csv)
    print(f"Total unique proteins: {len(reps)}", flush=True)

    done = 0
    n_ok = 0
    n_skipped = 0
    n_failed = 0
    t0 = time.time()

    with open(fail_log, "a") as logf, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(process_one, uid, sd, yaml_dir, msa_dir, args.msa_server_url, args.retries): uid
            for uid, sd in reps.items()
        }
        for fut in as_completed(futures):
            uid = futures[fut]
            try:
                _, status = fut.result()
            except Exception as e:  # noqa: BLE001
                status = f"CRASHED: {e}"

            done += 1
            if status == "ok":
                n_ok += 1
            elif status.startswith("skipped"):
                n_skipped += 1
            else:
                n_failed += 1
                logf.write(f"{uid}\t{status}\n")
                logf.flush()

            if done % 10 == 0 or done == len(reps):
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed > 0 else 0
                remaining = (len(reps) - done) / rate if rate > 0 else float("inf")
                print(
                    f"[{done}/{len(reps)}] ok={n_ok} skipped={n_skipped} failed={n_failed} "
                    f"elapsed={elapsed/60:.1f}min ETA={remaining/60:.1f}min",
                    flush=True,
                )

    print(f"\nDone. ok={n_ok} skipped={n_skipped} failed={n_failed} (see {fail_log} for failures)")
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
