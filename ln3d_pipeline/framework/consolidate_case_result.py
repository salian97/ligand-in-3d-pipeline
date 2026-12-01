"""
Consolidate one case's Boltz-2 output into a single CSV row, then delete
the companion files (confidence/plddt/affinity/pae/pde/pre_affinity JSON
and npz, plus boltz's own internal "processed/" cache for this stem),
keeping only the predicted structure file.

Used by a batch-mode single_case.sh (see
MetaFarmIntegration.create_batch_case_script) after a directory-batch
`boltz predict` call, once per YAML file in that batch: batching amortizes
checkpoint-load time across the whole directory, but success/failure and
result data are still tracked per individual case here, since one bad
input (e.g. an unembeddable ligand SMILES) can make boltz silently skip
just that one file while the batch as a whole exits 0.

Consolidates a case once its structure exists and, if the case asked for an
affinity prediction, its affinity output too. Affinity is a second pass that
runs after structure prediction within the same boltz invocation, so a case
can have a valid .cif before its affinity_*.json exists yet (e.g. if the
affinity pass for that batch hasn't run yet, or previously crashed partway
through). It's tempting to consolidate as soon as the .cif appears, but
pre_affinity_*.npz - which gets deleted as one of the "companion files" - is
exactly what boltz needs to compute affinity on a *later* invocation; delete
it before affinity has actually run and every future attempt at that case
hits a hard FileNotFoundError instead of gracefully computing it, since
boltz's --override-off default sees the existing .cif and never regenerates
the structure that would recreate it. So for a case that wants affinity, no
affinity_*.json yet means "not ready", not "no affinity".

Whether a case wants one is read from boltz's own processed/records/<stem>.json,
whose "affinity" key boltz sets from the YAML's properties block and uses to
decide both whether to write pre_affinity_*.npz (data/write/writer.py) and
whether to run the affinity pass at all (filter_inputs_affinity in main.py).
Not every case has one: Boltz only predicts affinity for small-molecule
ligands, so a protein-protein or protein-nucleic-acid case never produces an
affinity_*.json. Waiting for one would strand every such case as
PERMANENT_FAIL_MAX_ROUNDS with a perfectly good structure on disk.

Exit code 0 = consolidated successfully (CSV row written, companion files
deleted, only the .cif structure kept). Exit code 1 = not ready to
consolidate yet - no structure was produced for this case (boltz skipped it,
or the output couldn't be parsed), the case wants affinity and it hasn't been
computed yet, or the case was already consolidated by an earlier pass -
nothing is deleted in that case, so partial output is left in place for
debugging or a later retry, and no CSV row is written.

Usage:
    python -m ln3d_pipeline.framework.consolidate_case_result \
        --out-dir /path/to/shared/out_dir \
        --subdir-name 000000 \
        --stem 0257623_cluster400_..._P \
        --results-csv /path/to/RESULTS/results.JOBID.csv
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

# Scalar confidence metrics from Boltz's own confidence_*.json (see
# boltz/data/write/writer.py) - one value per case, safe to keep as plain
# CSV columns.
_CONFIDENCE_SCALAR_FIELDS = [
    "confidence_score", "ptm", "iptm", "ligand_iptm", "protein_iptm",
    "complex_plddt", "complex_iplddt", "complex_pde", "complex_ipde",
]


def _read_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else {}


def _read_npz_as_json(path: Path, array_key: str):
    if not path.is_file():
        return None
    with np.load(path) as npz:
        return json.dumps(npz[array_key].tolist())


def consolidate_one(out_dir, subdir_name: str, stem: str, results_csv) -> int:
    """Consolidate one case; see module docstring for the exact contract.

    Importable directly (no subprocess) for bulk callers like the cache
    cleanup sweep, which may need to do this for many stranded cases across
    many batches. Exit-code semantics (0/1) are unchanged from the original
    CLI-only implementation so existing callers keep working.
    """
    batch_root = Path(out_dir) / f"boltz_results_{subdir_name}"
    pred_dir = batch_root / "predictions" / stem

    cif_candidates = sorted(pred_dir.glob(f"{stem}_model_*.cif")) if pred_dir.is_dir() else []
    if not cif_candidates:
        return 1  # boltz skipped this case (e.g. unembeddable ligand) - nothing to consolidate
    cif_path = cif_candidates[0]

    confidence_path = pred_dir / f"confidence_{stem}_model_0.json"
    plddt_path = pred_dir / f"plddt_{stem}_model_0.npz"
    pae_path = pred_dir / f"pae_{stem}_model_0.npz"
    pde_path = pred_dir / f"pde_{stem}_model_0.npz"
    pre_affinity_path = pred_dir / f"pre_affinity_{stem}.npz"
    affinity_path = pred_dir / f"affinity_{stem}.json"

    record_path = batch_root / "processed" / "records" / f"{stem}.json"
    if not record_path.is_file():
        # The record is deleted as the last step of a successful consolidation,
        # so a structure with no record is a case that has already been
        # consolidated. Re-consolidating would append a duplicate results row.
        return 1

    try:
        wants_affinity = _read_json(record_path).get("affinity") is not None
    except Exception as e:  # noqa: BLE001 - an unreadable record is "not ready"
        sys.stderr.write(f"consolidate_case_result: cannot read record for {stem}: {e}\n")
        return 1

    if wants_affinity and not affinity_path.is_file():
        # Structure is done but affinity hasn't run yet for this case - not
        # ready. Do NOT delete pre_affinity.npz (or anything else): boltz
        # needs it intact to compute affinity on a later invocation.
        return 1

    try:
        confidence = _read_json(confidence_path)
        plddt_json = _read_npz_as_json(plddt_path, "plddt")
        affinity = _read_json(affinity_path)
    except Exception as e:  # noqa: BLE001 - treat any parse problem as "not consolidatable"
        sys.stderr.write(f"consolidate_case_result: failed to parse outputs for {stem}: {e}\n")
        return 1

    row = {"case": stem, "cif_path": str(cif_path)}
    for field in _CONFIDENCE_SCALAR_FIELDS:
        row[field] = confidence.get(field)
    row["plddt_per_residue"] = plddt_json
    row["affinity_pred_value"] = affinity.get("affinity_pred_value")
    row["affinity_probability_binary"] = affinity.get("affinity_probability_binary")
    if "chains_ptm" in confidence:
        row["chains_ptm"] = json.dumps(confidence["chains_ptm"])
    if "pair_chains_iptm" in confidence:
        row["pair_chains_iptm"] = json.dumps(confidence["pair_chains_iptm"])

    results_csv = Path(results_csv)
    write_header = not results_csv.exists()
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(results_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    # Row is safely on disk - now it's safe to delete everything except the
    # structure itself. pae/pde are large O(residues^2) matrices, not
    # requested to be kept, and are dropped here rather than embedded.
    for p in [confidence_path, plddt_path, pae_path, pde_path, pre_affinity_path, affinity_path]:
        if p.is_file():
            p.unlink()

    processed_root = batch_root / "processed"
    for subfolder, suffix in [("records", ".json"), ("structures", ".npz"), ("mols", ".pkl"), ("constraints", ".npz")]:
        p = processed_root / subfolder / f"{stem}{suffix}"
        if p.is_file():
            p.unlink()

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True, help="The --out_dir passed to boltz predict")
    parser.add_argument("--subdir-name", required=True, help="Name of the batch directory boltz was pointed at (out_dir/boltz_results_<subdir-name>/...)")
    parser.add_argument("--stem", required=True, help="YAML filename stem (without .yaml) for this specific case")
    parser.add_argument("--results-csv", required=True, help="Per-metajob CSV to append this case's row to")
    args = parser.parse_args()

    return consolidate_one(args.out_dir, args.subdir_name, args.stem, args.results_csv)


if __name__ == "__main__":
    sys.exit(main())
