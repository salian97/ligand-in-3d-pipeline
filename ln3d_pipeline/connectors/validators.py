"""
Structure quality assessment: PoseBusters, DockQ and PRODIGY.

These are the cheap half of the connector interface. A validator reads a
structure that already exists on disk and reports columns about it -- no
scheduler, no GPU, no retry policy, no farm. They run against
`consolidated/structures/` after a run has finished, which is why they could be
built before the predictor half of the interface was settled.

Each covers a different claim in section 2.10 of the paper, and each applies
to a different set of ligand types. That routing is not cosmetic: pointing a
tool at a complex it was not built for produces a crash, not a bad score.
PRODIGY models protein--protein interfaces, so handing it a protein plus a
one-residue small-molecule chain raises deep inside Biopython.

| Tool        | Reports                         | Applies to              | Needs a reference? |
|-------------|---------------------------------|-------------------------|--------------------|
| PoseBusters | pose physical validity          | small molecules         | no                 |
| PRODIGY     | predicted binding free energy   | protein, antibody       | no                 |
| DockQ       | interface quality, CAPRI class  | all macromolecular      | **yes**            |

DockQ compares a prediction against an experimental counterpart, so it only
runs where one is supplied. That is a property of the measure, not a gap: the
paper's own DockQ figures come from a curated benchmark subset, not from the
whole resource.

All three were verified against real Boltz-2 output from the 03-06-2026 run
before this module was written -- including that DockQ scores a structure
against itself as exactly 1.000, which is the sanity check that says the
wiring is right.
"""

import warnings
from pathlib import Path
from typing import List, Optional

from ln3d_pipeline.connectors.base import (
    Availability,
    ValidationSkipped,
    Validator,
    distribution_version,
)

#: CAPRI quality bands, as section 2.9 reports them. Descending, so the first
#: threshold a score clears is its class.
CAPRI_BANDS = ((0.80, "High"), (0.49, "Medium"), (0.23, "Acceptable"), (0.0, "Incorrect"))


def capri_class(dockq: float) -> str:
    """The CAPRI-equivalent band for a DockQ score."""
    for threshold, label in CAPRI_BANDS:
        if dockq >= threshold:
            return label
    return "Incorrect"


def load_structure(path):
    """Parse a structure, whether it is mmCIF or PDB.

    Boltz-2 writes mmCIF and HADDOCK3 writes PDB, so this has to cope with
    both. Biopython's parsers warn freely about perfectly ordinary files, so
    the noise is suppressed rather than printed once per structure across
    thousands of them.
    """
    from Bio.PDB import MMCIFParser, PDBParser

    path = Path(path)
    parser = PDBParser(QUIET=True) if path.suffix.lower() == ".pdb" else MMCIFParser(QUIET=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return parser.get_structure(path.stem, str(path))


def polymer_chain_ids(structure) -> List[str]:
    """Chains made of standard residues, i.e. everything but the ligand.

    A small-molecule ligand arrives as a chain holding a single residue whose
    hetero-flag is set; a polymer chain's residues have a blank flag.
    """
    chains = []
    for chain in structure[0]:
        if any(residue.id[0] == " " for residue in chain):
            chains.append(chain.id)
    return chains


def write_ligand_sdf(structure, destination: Path) -> Optional[Path]:
    """Extract the non-polymer residues into an SDF, or None if there are none.

    Needed because this RDKit build has no mmCIF reader -- `MolFromMmcifFile`
    does not exist in 2024.09 -- so the ligand goes out through Biopython as
    PDB and comes back in through RDKit.
    """
    from Bio.PDB import PDBIO, Select
    from rdkit import Chem

    class LigandOnly(Select):
        def accept_residue(self, residue):
            return residue.id[0] != " "

    ligands = [r for r in structure[0].get_residues() if r.id[0] != " "]
    if not ligands:
        return None

    # Boltz-2 names its ligand residue LIG1, which is four characters. PDB's
    # residue-name field is three, so PDBIO overflows it into the next column
    # and every atom line comes out misaligned -- RDKit then cannot determine
    # a single element and returns None. Renaming to a legal three-character
    # code fixes the alignment and the ligand parses.
    for residue in ligands:
        if len(residue.get_resname()) > 3:
            residue.resname = "LIG"

    destination = Path(destination)
    intermediate = destination.with_suffix(".pdb")
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(intermediate), LigandOnly())

    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    try:
        molecule = Chem.MolFromPDBFile(str(intermediate), sanitize=False, removeHs=False)
    finally:
        RDLogger.EnableLog("rdApp.*")
        intermediate.unlink(missing_ok=True)
    if molecule is None:
        return None

    writer = Chem.SDWriter(str(destination))
    try:
        writer.write(molecule)
    finally:
        writer.close()
    return destination


class PoseBustersValidator(Validator):
    """Physical plausibility of a predicted ligand pose."""

    name = "posebusters"
    role = "Pose physical validity (geometry, stereochemistry, clashes)"
    paper_section = "2.10, Figure 1"
    extra = "validation"
    ligand_types = ("small_molecule",)
    columns = ("posebusters_passed", "posebusters_total", "posebusters_failed")

    def availability(self) -> Availability:
        found = distribution_version("posebusters")
        return Availability(
            name=self.name, installed=found is not None, version=found or "",
            detail="pose validity checks",
            remedy="pip install 'ln3d-pipeline[validation]'",
        )

    def validate(self, structure_path, row: dict) -> dict:
        from posebusters import PoseBusters

        structure = load_structure(structure_path)
        sdf = Path(structure_path).with_suffix(".ligand.sdf")
        try:
            if write_ligand_sdf(structure, sdf) is None:
                raise ValidationSkipped("no ligand could be extracted from the structure")
            # The "mol" configuration checks the molecule on its own: bond
            # lengths and angles, stereochemistry, ring planarity, internal
            # clashes. Protein-ligand clash checks need PoseBusters' "dock"
            # configuration, which also wants a reference pose we do not have.
            table = PoseBusters(config="mol").bust([str(sdf)], None, None)
        finally:
            sdf.unlink(missing_ok=True)

        if table.empty:
            raise ValidationSkipped("posebusters returned no result")
        checks = table.iloc[0]
        failed = [name for name in table.columns if not bool(checks[name])]
        return {
            "posebusters_passed": str(len(table.columns) - len(failed)),
            "posebusters_total": str(len(table.columns)),
            "posebusters_failed": ";".join(failed),
        }


class ProdigyValidator(Validator):
    """Contact-based binding free energy for a protein--protein interface."""

    name = "prodigy"
    role = "Predicted binding free energy"
    paper_section = "2.10"
    extra = "validation"
    # Not small molecules: prodigy-prot scores protein-protein interfaces and
    # raises on a one-residue ligand chain. PRODIGY-LIG is a separate package
    # for the protein-ligand case and is not wired up here.
    ligand_types = ("protein", "antibody")
    columns = ("prodigy_dg_kcal_mol", "prodigy_kd_m", "prodigy_contacts")

    def availability(self) -> Availability:
        found = distribution_version("prodigy-prot")
        return Availability(
            name=self.name, installed=found is not None, version=found or "",
            detail="protein-protein interfaces only",
            remedy="pip install 'ln3d-pipeline[validation]'",
        )

    def validate(self, structure_path, row: dict) -> dict:
        from prodigy_prot.predict_IC import Prodigy

        structure = load_structure(structure_path)
        chains = polymer_chain_ids(structure)
        if len(chains) < 2:
            raise ValidationSkipped("fewer than two polymer chains")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prodigy = Prodigy(structure, selection=chains[:2], temp=25.0)
            prodigy.predict()
        return {
            "prodigy_dg_kcal_mol": f"{prodigy.ba_val:.3f}",
            "prodigy_kd_m": f"{prodigy.kd_val:.4g}",
            "prodigy_contacts": str(sum(prodigy.bins.values())) if getattr(prodigy, "bins", None) else "",
        }


class DockQValidator(Validator):
    """Interface quality against an experimental reference structure."""

    name = "dockq"
    role = "Interface quality vs a reference (CAPRI class)"
    paper_section = "2.9, 2.10"
    extra = "validation"
    ligand_types = ("protein", "antibody", "dna", "rna")
    columns = ("dockq", "dockq_fnat", "dockq_irmsd", "dockq_lrmsd", "dockq_class")

    def availability(self) -> Availability:
        found = distribution_version("dockq")
        return Availability(
            name=self.name, installed=found is not None, version=found or "",
            detail="needs an experimental reference structure",
            remedy="pip install 'ln3d-pipeline[validation]'",
        )

    def validate(self, structure_path, row: dict) -> dict:
        reference = row.get("reference_structure") or ""
        if not reference:
            raise ValidationSkipped("no reference structure supplied")
        if not Path(reference).is_file():
            raise ValidationSkipped(f"reference not found: {reference}")

        from DockQ.DockQ import load_PDB, run_on_all_native_interfaces

        model = load_PDB(str(structure_path))
        native = load_PDB(str(reference))
        results, _ = run_on_all_native_interfaces(model, native)
        if not results:
            raise ValidationSkipped("no common interface with the reference")

        # Several interfaces are possible; report the best, which is the
        # convention DockQ's own command line follows.
        best = max(results.values(), key=lambda r: r.get("DockQ", 0.0))
        score = float(best.get("DockQ", 0.0))
        return {
            "dockq": f"{score:.4f}",
            "dockq_fnat": f"{float(best.get('fnat', 0.0)):.4f}",
            "dockq_irmsd": f"{float(best.get('iRMSD', 0.0)):.3f}",
            "dockq_lrmsd": f"{float(best.get('LRMSD', 0.0)):.3f}",
            "dockq_class": capri_class(score),
        }
