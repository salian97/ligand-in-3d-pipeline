"""
Free-ligand conformer generation (paper section 2.3).

For every small-molecule ligand in a run: embed N 3D conformers with
ETKDGv3, minimise each one with MMFF94, and write the ensemble as a single
multi-conformer SDF.

Ported from `0_free_ligands.py` in the OpenMM container repository, where
this stage lived while it was run by hand. Only the RDKit half is ported.
Section 2.3 claims ETKDG embedding and MMFF94 minimisation and nothing
further, so the OpenFF/OpenMM bound-ligand work -- and the 2.1 GB Apptainer
image it needs -- stays out of this repository.

Four things differ from the original, deliberately:

* It runs once per **unique ligand**, not once per input row. A ligand
  paired with forty targets is one molecule and needs one ensemble.
* A molecule RDKit cannot MMFF-type still gets its conformers written, with
  `Minimized: false` on each, instead of being silently dropped. Same rule
  as everywhere else in this pipeline: every input is either produced or
  explained, never quietly lost.
* Energies go into one `conformers.csv` for the whole run instead of a
  two-line CSV per molecule. Thousands of tiny files is the access pattern
  shared parallel filesystems handle worst.
* Parallelism is per-molecule and bounded by `SLURM_CPUS_PER_TASK`. Off a
  compute node it stays single-process rather than loading a login node.

Embedding fewer conformers than requested is normal, not an error: ETKDG
gives up on some ring systems. The per-ligand count is recorded so the
shortfall is visible rather than assumed.
"""

import csv
import os
from dataclasses import asdict, dataclass, fields
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

#: RDKit is a hard requirement here, and the default failure is unhelpful on a
#: cluster: a bare `ModuleNotFoundError: No module named 'rdkit'` repeated once
#: per test gives no hint that the fix is one `module load`. Two people lost
#: time to exactly that on 2026-12-08, so the import says what to do.
_RDKIT_REMEDY = (
    "RDKit is required by this module and is not importable.\n"
    "  On an Alliance cluster:  module load rdkit/2024.09.6\n"
    "  Anywhere else:           pip install rdkit\n"
    "  Careful: `module load ... | something` silently does nothing -- a pipe\n"
    "  runs module in a subshell, so the environment changes are discarded.\n"
    "  Use a redirection (>/dev/null) if you want to quieten it."
)

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
except ModuleNotFoundError as _exc:  # pragma: no cover - env specific
    raise ModuleNotFoundError(_RDKIT_REMEDY) from _exc

from ln3d_pipeline.schema import (
    LIGAND_ID_COLUMN,
    LIGAND_SMILES_COLUMN,
    LIGAND_TYPE_COLUMN,
    LigandType,
)

#: Matches the hand-run script this was ported from, and the count section
#: 2.3 of the paper reports.
DEFAULT_N_CONFORMERS = 10

#: Fixed so a rerun of the same input reproduces the same coordinates. The
#: seed is per-molecule, so results do not depend on how work was split
#: across workers.
DEFAULT_SEED = 42

# --- Status values, reported per ligand in conformers.csv ---
OK = "OK"
PARTIAL_MINIMIZATION = "PARTIAL_MINIMIZATION"
NOT_MINIMIZED = "NOT_MINIMIZED"
EMBEDDING_FAILED = "EMBEDDING_FAILED"
UNPARSEABLE_SMILES = "UNPARSEABLE_SMILES"

# --- SDF property names written on every conformer ---
LIGAND_ID_PROP = "Ligand ID"
SMILES_PROP = "SMILES"
CONFORMER_ID_PROP = "Conformer ID"
MINIMIZED_PROP = "Minimized"
ENERGY_PROP = "MMFF94 Energy (kcal/mol)"


@dataclass
class ConformerResult:
    """One row of conformers.csv: what happened to one ligand."""

    ligand_id: str
    smiles: str
    status: str
    n_requested: int
    n_embedded: int
    n_minimized: int
    min_energy: Optional[float]
    mean_energy: Optional[float]
    sdf: str
    detail: str


def _cell(row: dict, column: str) -> str:
    """A row value as a clean string.

    Mirrors the NaN handling in framework.yaml_generator: a missing cell can
    arrive as a float NaN, whose str() is the string 'nan' -- which has bitten
    this pipeline before and must never be treated as data.
    """
    value = row.get(column, "")
    if value is None:
        return ""
    if isinstance(value, float) and value != value:  # NaN
        return ""
    return str(value).strip()


def small_molecule_ligands(frame) -> List[Tuple[str, str]]:
    """Unique (ligand id, SMILES) pairs for the small-molecule rows.

    Order is first-seen, so the work list is stable across runs. Only
    `small_molecule` rows are included: ETKDG embeds a molecule from a
    SMILES string, which is not what a protein, antibody, DNA or RNA ligand
    carries.

    If one ligand id appears with two different SMILES, the first spelling
    wins. That is a contradiction in the source database rather than
    something this stage can resolve.
    """
    seen: Dict[str, str] = {}
    for row in frame.to_dict("records"):
        if _cell(row, LIGAND_TYPE_COLUMN) != LigandType.SMALL_MOLECULE.value:
            continue
        ligand_id = _cell(row, LIGAND_ID_COLUMN)
        smiles = _cell(row, LIGAND_SMILES_COLUMN)
        if not ligand_id or not smiles:
            continue
        seen.setdefault(ligand_id, smiles)
    return list(seen.items())


def _generate_one(
    ligand_id: str, smiles: str, sdf_dir: str, n_conformers: int, seed: int
) -> ConformerResult:
    """Embed, minimise and write one ligand's ensemble.

    A module-level function taking only picklable arguments, because it is
    the unit of work handed to a multiprocessing pool.
    """
    def failure(status: str, detail: str) -> ConformerResult:
        return ConformerResult(
            ligand_id=ligand_id, smiles=smiles, status=status,
            n_requested=n_conformers, n_embedded=0, n_minimized=0,
            min_energy=None, mean_energy=None, sdf="", detail=detail,
        )

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return failure(UNPARSEABLE_SMILES, "RDKit could not parse the SMILES")

    # Hydrogens must be explicit before embedding: ETKDG places them, and
    # MMFF94 needs them to type the molecule correctly.
    mol_h = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    conformer_ids = list(AllChem.EmbedMultipleConfs(mol_h, n_conformers, params))
    if not conformer_ids:
        return failure(EMBEDDING_FAILED, "ETKDGv3 produced no conformers")

    # MMFF typing is a property of the molecule, not of a conformer, so it is
    # computed once. None means MMFF94 has no parameters for this molecule --
    # unusual elements and metal centres are the usual causes.
    mmff_properties = AllChem.MMFFGetMoleculeProperties(mol_h)

    energies: Dict[int, float] = {}
    if mmff_properties is not None:
        for conformer_id in conformer_ids:
            force_field = AllChem.MMFFGetMoleculeForceField(
                mol_h, mmff_properties, confId=conformer_id
            )
            if force_field is None:
                continue
            force_field.Minimize()
            energies[conformer_id] = force_field.CalcEnergy()

    sdf_path = Path(sdf_dir) / f"{ligand_id}.sdf"
    # Ligand ids are validated upstream to contain only letters, digits, '.'
    # and '-', so they are safe to use as filenames unescaped.
    writer = Chem.SDWriter(str(sdf_path))
    try:
        for conformer_id in conformer_ids:
            mol_h.SetProp(LIGAND_ID_PROP, ligand_id)
            mol_h.SetProp(SMILES_PROP, smiles)
            mol_h.SetProp(CONFORMER_ID_PROP, str(conformer_id))
            # Cleared rather than overwritten, so an unminimised conformer
            # cannot inherit the previous one's energy.
            if mol_h.HasProp(ENERGY_PROP):
                mol_h.ClearProp(ENERGY_PROP)
            if conformer_id in energies:
                mol_h.SetProp(MINIMIZED_PROP, "true")
                mol_h.SetProp(ENERGY_PROP, f"{energies[conformer_id]:.4f}")
            else:
                mol_h.SetProp(MINIMIZED_PROP, "false")
            writer.write(mol_h, confId=conformer_id)
    finally:
        writer.close()

    if mmff_properties is None:
        status, detail = NOT_MINIMIZED, "MMFF94 has no parameters for this molecule"
    elif not energies:
        status, detail = NOT_MINIMIZED, "MMFF94 force field could not be built"
    elif len(energies) < len(conformer_ids):
        status = PARTIAL_MINIMIZATION
        detail = f"{len(conformer_ids) - len(energies)} conformer(s) could not be minimised"
    else:
        status = OK
        detail = ""

    if len(conformer_ids) < n_conformers and status == OK:
        detail = f"ETKDGv3 embedded {len(conformer_ids)} of {n_conformers} requested"

    return ConformerResult(
        ligand_id=ligand_id,
        smiles=smiles,
        status=status,
        n_requested=n_conformers,
        n_embedded=len(conformer_ids),
        n_minimized=len(energies),
        min_energy=min(energies.values()) if energies else None,
        mean_energy=sum(energies.values()) / len(energies) if energies else None,
        sdf=sdf_path.name,
        detail=detail,
    )


def worker_count(requested: Optional[int] = None) -> int:
    """How many processes to run conformer generation across.

    Defaults to the job's CPU allocation. Outside a job it defaults to one:
    this module is called from Stage A, which runs under sbatch, and a
    multi-process RDKit run is exactly the kind of work that must not land
    on a shared login node.
    """
    if requested is not None:
        return max(1, int(requested))
    allocated = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocated and allocated.isdigit():
        return max(1, int(allocated))
    return 1


def generate_all(
    ligands: Sequence[Tuple[str, str]],
    sdf_dir: Path,
    *,
    n_conformers: int = DEFAULT_N_CONFORMERS,
    seed: int = DEFAULT_SEED,
    workers: Optional[int] = None,
) -> List[ConformerResult]:
    """Generate an ensemble for every (ligand id, SMILES) pair given."""
    if not ligands:
        return []

    sdf_dir = Path(sdf_dir)
    sdf_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(lid, smiles, str(sdf_dir), n_conformers, seed) for lid, smiles in ligands]

    n_workers = min(worker_count(workers), len(jobs))
    if n_workers == 1:
        return [_generate_one(*job) for job in jobs]

    # chunksize=1 because per-molecule cost varies by orders of magnitude
    # with rotatable-bond count; larger chunks leave workers idle at the end.
    with Pool(n_workers) as pool:
        return pool.starmap(_generate_one, jobs, chunksize=1)


def summarize(results: Sequence[ConformerResult]) -> dict:
    """Counts for stage_a_stats.json."""
    by_status: Dict[str, int] = {}
    for result in results:
        by_status[result.status] = by_status.get(result.status, 0) + 1
    embedded = [r.n_embedded for r in results if r.n_embedded]
    return {
        "n_ligands": len(results),
        "n_conformers_written": sum(r.n_embedded for r in results),
        "mean_conformers_per_ligand": round(sum(embedded) / len(embedded), 2) if embedded else 0,
        "by_status": by_status,
    }


def write_report(results: Sequence[ConformerResult], out_path: Path) -> None:
    """One row per ligand, so every ligand is either produced or explained."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [f.name for f in fields(ConformerResult)]
    with open(out_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for result in results:
            row = asdict(result)
            for key in ("min_energy", "mean_energy"):
                row[key] = "" if row[key] is None else f"{row[key]:.4f}"
            writer.writerow(row)
