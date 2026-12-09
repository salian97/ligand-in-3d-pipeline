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

With --structures, the structure itself is moved into a container (see
ln3d_pipeline.aggregate) instead of being left on disk, and the whole
predictions/<stem>/ directory goes with it. That is the difference between a
run costing two inodes per case and costing none, which at 400,000 cases is
the difference between finishing and dying on file creation partway through.

The ordering is the point, and it is the same discipline this file already
applied to boltz's companion files: write the structure, read it back, write
the CSV row that now points into the container, and only then delete. Every
intermediate crash leaves either a duplicate (harmless - the container
replaces by key and combine_results dedupes by case) or an orphan the
pre-batch sweep collects. None of them loses the structure.

Usage:
    python -m ln3d_pipeline.framework.consolidate_case_result \
        --out-dir /path/to/shared/out_dir \
        --subdir-name 000000 \
        --stem 0257623_cluster400_..._P \
        --results-csv /path/to/RESULTS/results.JOBID.csv \
        [--structures /path/to/RESULTS/structures.JOBID.sqlite]
        [--output-format sqlite|zip|files]
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

try:  # as a module, the normal case
    from ..aggregate import FILES, AggregateError, locator, open_aggregator
    from ..schema import parse_case_stem
except ImportError:  # as a script, which is how a farm job invokes this
    # See create_batch_case_script's `framework_dir` note: a farm job runs
    # with whatever environment job_script.sh set up, which has no reason to
    # put this project on PYTHONPATH, so the file is invoked by absolute
    # path and relative imports have no parent package to resolve against.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from ln3d_pipeline.aggregate import FILES, AggregateError, locator, open_aggregator
    from ln3d_pipeline.schema import parse_case_stem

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


def _store_structure(cif_path: Path, stem: str, structures, output_format: str):
    """Put one structure in a container and return the locator for its row.

    Returns None if it could not be stored, which the caller must treat as
    "not ready" rather than pressing on: the row is a promise that the
    structure is retrievable, and writing one we could not store would make
    the case look finished while its only copy is about to be deleted.

    An unparseable stem is the same kind of refusal. The container is keyed
    on the pair, so without one there is no key to store under -- and a
    fabricated key would be worse than failing, because the structure would
    be unfindable by the only name anything downstream knows it by.
    """
    case = parse_case_stem(stem)
    if case is None:
        sys.stderr.write(f"consolidate_case_result: cannot parse case stem {stem!r}\n")
        return None
    try:
        with open_aggregator(output_format, structures) as store:
            stored = store.write(case.pair, cif_path)
            # Read it back before anything is deleted. `read` verifies the
            # stored sha256, so this catches a truncated or mis-committed
            # blob while the original is still on disk -- which is the only
            # moment at which catching it is any use.
            if len(store.read(case.pair)) != stored.bytes:
                raise AggregateError("stored structure did not read back intact")
    except (AggregateError, OSError) as e:
        sys.stderr.write(f"consolidate_case_result: cannot store {stem}: {e}\n")
        return None
    return locator(output_format, structures, case.pair), stored.format


def consolidate_one(
    out_dir,
    subdir_name: str,
    stem: str,
    results_csv,
    structures=None,
    output_format: str = FILES,
) -> int:
    """Consolidate one case; see module docstring for the exact contract.

    Importable directly (no subprocess) for bulk callers like the cache
    cleanup sweep, which may need to do this for many stranded cases across
    many batches. Exit-code semantics (0/1) are unchanged from the original
    CLI-only implementation so existing callers keep working.

    `structures` names a container to move the structure into; without it the
    structure stays where boltz wrote it and this behaves exactly as it
    always has. That default is deliberate: every existing caller and test
    keeps its old meaning, and aggregation is something a run opts into.
    """
    aggregating = bool(structures) and output_format != FILES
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

    structure_location = str(cif_path)
    structure_format = cif_path.suffix.lower().lstrip(".") or "cif"
    if aggregating:
        stored = _store_structure(cif_path, stem, structures, output_format)
        if stored is None:
            return 1  # nothing deleted; the structure is still on disk
        structure_location, structure_format = stored

    # `subdir` is written rather than left to be parsed back out of the
    # structure path. cleanup_source_yamls used to recover it with a regex
    # over `.../boltz_results_<subdir>/predictions/...`, which a container
    # locator has no reason to contain -- and the value was known here all
    # along, so reconstructing it downstream was always the weaker option.
    row = {
        "case": stem,
        "cif_path": structure_location,
        "structure_format": structure_format,
        "subdir": subdir_name,
    }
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

    # The structure is in the container and the row points at it there, so
    # the loose copy is now redundant -- and so is the directory holding it,
    # which is the second of the two inodes per case this phase exists to
    # reclaim. Dropped *before* the record below so that a crash in between
    # leaves a record with no structure (re-reading as "not ready", four
    # small files the sweep collects) rather than a structure with no record
    # (re-reading as "already done", with the cif and its directory leaking
    # for the rest of the run).
    if aggregating and pred_dir.is_dir():
        shutil.rmtree(pred_dir, ignore_errors=True)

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
    parser.add_argument("--structures", default=None, help="Container to move the structure into (one per metajob, merged by Stage D). Omit to leave structures on disk as before.")
    parser.add_argument("--output-format", default=FILES, help="sqlite, zip or files (default: files, i.e. no aggregation)")
    args = parser.parse_args()

    return consolidate_one(
        args.out_dir, args.subdir_name, args.stem, args.results_csv,
        structures=args.structures, output_format=args.output_format,
    )


if __name__ == "__main__":
    sys.exit(main())
