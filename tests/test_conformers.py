"""
Tests for free-ligand conformer generation (ln3d_pipeline.conformers).

Deliberately small molecules and low conformer counts: the point is the
contract -- what gets written, what gets reported, what is reproducible --
not the chemistry, which is RDKit's.
"""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ln3d_pipeline import conformers
from ln3d_pipeline.schema import (
    LIGAND_ID_COLUMN,
    LIGAND_SMILES_COLUMN,
    LIGAND_TYPE_COLUMN,
    TARGET_ID_COLUMN,
    TARGET_SEQUENCE_COLUMN,
)

ETHANOL = "CCO"
ASPIRIN = "CC(=O)OC1=CC=CC=C1C(=O)O"


def sdf_record_count(path: Path) -> int:
    """How many conformer frames an SDF holds."""
    return sum(1 for line in path.read_text().splitlines() if line.strip() == "$$$$")


class GenerateOneTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.out = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_valid_ligand_yields_an_sdf_of_minimised_conformers(self):
        result = conformers.generate_all(
            [("LIG001", ASPIRIN)], self.out, n_conformers=3, workers=1
        )[0]

        self.assertEqual(result.status, conformers.OK)
        self.assertEqual(result.n_embedded, 3)
        self.assertEqual(result.n_minimized, 3)
        self.assertIsNotNone(result.min_energy)
        self.assertEqual(result.sdf, "LIG001.sdf")

        written = self.out / "LIG001.sdf"
        self.assertTrue(written.is_file())
        self.assertEqual(sdf_record_count(written), 3)

    def test_every_conformer_carries_its_identity_and_energy(self):
        conformers.generate_all([("LIG001", ETHANOL)], self.out, n_conformers=2, workers=1)
        text = (self.out / "LIG001.sdf").read_text()

        for prop in (conformers.LIGAND_ID_PROP, conformers.SMILES_PROP,
                     conformers.CONFORMER_ID_PROP, conformers.MINIMIZED_PROP,
                     conformers.ENERGY_PROP):
            self.assertIn(f"<{prop}>", text, f"{prop} missing from the SDF")
        # One conformer id per frame, not the same one twice.
        self.assertIn("3D", text)
        self.assertEqual(sdf_record_count(self.out / "LIG001.sdf"), 2)

    def test_the_same_seed_reproduces_the_same_coordinates(self):
        first = self.out / "a"
        second = self.out / "b"
        for target in (first, second):
            conformers.generate_all(
                [("LIG001", ASPIRIN)], target, n_conformers=3,
                seed=conformers.DEFAULT_SEED, workers=1,
            )
        self.assertEqual(
            (first / "LIG001.sdf").read_bytes(),
            (second / "LIG001.sdf").read_bytes(),
            "a fixed seed must make conformer generation reproducible",
        )

    def test_an_unparseable_smiles_is_reported_rather_than_raised(self):
        result = conformers.generate_all(
            [("LIG001", "not-a-smiles")], self.out, n_conformers=3, workers=1
        )[0]

        self.assertEqual(result.status, conformers.UNPARSEABLE_SMILES)
        self.assertEqual(result.n_embedded, 0)
        self.assertEqual(result.sdf, "")
        self.assertTrue(result.detail)
        self.assertFalse((self.out / "LIG001.sdf").exists())

    def test_every_ligand_appears_in_the_report_whatever_happened_to_it(self):
        results = conformers.generate_all(
            [("GOOD1", ETHANOL), ("BAD1", "@@@"), ("GOOD2", ASPIRIN)],
            self.out, n_conformers=2, workers=1,
        )
        report = self.out / "conformers.csv"
        conformers.write_report(results, report)

        with open(report) as handle:
            rows = list(csv.DictReader(handle))

        self.assertEqual([r["ligand_id"] for r in rows], ["GOOD1", "BAD1", "GOOD2"])
        self.assertEqual(rows[1]["status"], conformers.UNPARSEABLE_SMILES)
        self.assertEqual(rows[1]["min_energy"], "", "a failure has no energy to report")
        self.assertNotEqual(rows[0]["min_energy"], "")

    def test_an_empty_work_list_is_not_an_error(self):
        self.assertEqual(conformers.generate_all([], self.out), [])


class LigandSelectionTest(unittest.TestCase):
    """Which rows conformer generation is for, and how often."""

    @staticmethod
    def frame(rows):
        return pd.DataFrame(rows)

    def test_only_small_molecule_rows_are_selected(self):
        frame = self.frame([
            {LIGAND_ID_COLUMN: "SM1", LIGAND_TYPE_COLUMN: "small_molecule",
             LIGAND_SMILES_COLUMN: ETHANOL, TARGET_ID_COLUMN: "T1",
             TARGET_SEQUENCE_COLUMN: "MKV"},
            {LIGAND_ID_COLUMN: "PROT1", LIGAND_TYPE_COLUMN: "protein",
             LIGAND_SMILES_COLUMN: "", TARGET_ID_COLUMN: "T1",
             TARGET_SEQUENCE_COLUMN: "MKV"},
            {LIGAND_ID_COLUMN: "RNA1", LIGAND_TYPE_COLUMN: "rna",
             LIGAND_SMILES_COLUMN: "", TARGET_ID_COLUMN: "T2",
             TARGET_SEQUENCE_COLUMN: "MKV"},
        ])
        self.assertEqual(conformers.small_molecule_ligands(frame), [("SM1", ETHANOL)])

    def test_a_ligand_paired_with_many_targets_is_generated_once(self):
        frame = self.frame([
            {LIGAND_ID_COLUMN: "SM1", LIGAND_TYPE_COLUMN: "small_molecule",
             LIGAND_SMILES_COLUMN: ETHANOL, TARGET_ID_COLUMN: t,
             TARGET_SEQUENCE_COLUMN: "MKV"}
            for t in ("T1", "T2", "T3", "T4")
        ])
        self.assertEqual(conformers.small_molecule_ligands(frame), [("SM1", ETHANOL)])

    def test_a_missing_smiles_cell_is_skipped_not_stringified(self):
        # float('nan') reaching str() produces the string 'nan', which has
        # been a real bug in this pipeline before.
        frame = self.frame([
            {LIGAND_ID_COLUMN: "CCD1", LIGAND_TYPE_COLUMN: "small_molecule",
             LIGAND_SMILES_COLUMN: float("nan"), TARGET_ID_COLUMN: "T1",
             TARGET_SEQUENCE_COLUMN: "MKV"},
            {LIGAND_ID_COLUMN: "SM1", LIGAND_TYPE_COLUMN: "small_molecule",
             LIGAND_SMILES_COLUMN: ETHANOL, TARGET_ID_COLUMN: "T1",
             TARGET_SEQUENCE_COLUMN: "MKV"},
        ])
        self.assertEqual(conformers.small_molecule_ligands(frame), [("SM1", ETHANOL)])


class WorkerCountTest(unittest.TestCase):
    """Parallelism must never exceed what the scheduler granted."""

    def setUp(self):
        import os
        self._os = os
        self._saved = os.environ.get("SLURM_CPUS_PER_TASK")

    def tearDown(self):
        if self._saved is None:
            self._os.environ.pop("SLURM_CPUS_PER_TASK", None)
        else:
            self._os.environ["SLURM_CPUS_PER_TASK"] = self._saved

    def test_it_follows_the_slurm_allocation(self):
        self._os.environ["SLURM_CPUS_PER_TASK"] = "4"
        self.assertEqual(conformers.worker_count(), 4)

    def test_outside_a_job_it_stays_single_process(self):
        self._os.environ.pop("SLURM_CPUS_PER_TASK", None)
        self.assertEqual(
            conformers.worker_count(), 1,
            "a login node must not be loaded with a multi-process RDKit run",
        )

    def test_an_explicit_request_wins(self):
        self._os.environ["SLURM_CPUS_PER_TASK"] = "4"
        self.assertEqual(conformers.worker_count(2), 2)


class StageAIntegrationTest(unittest.TestCase):
    """Conformers are only useful if Stage A actually produces them."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        import ln3d_pipeline.config.cluster_settings as cs
        self._cs = cs
        self._saved = (cs.STATE_DIR, cs.RUN_LEDGER_PATH, cs.N_CONFORMERS)
        cs.STATE_DIR = self.work / "state"
        cs.RUN_LEDGER_PATH = cs.STATE_DIR / "run_ledger.csv"
        cs.N_CONFORMERS = 2  # keep the test quick

        self.input_csv = self.work / "input.csv"
        with open(self.input_csv, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([LIGAND_ID_COLUMN, LIGAND_TYPE_COLUMN,
                             LIGAND_SMILES_COLUMN, TARGET_ID_COLUMN,
                             TARGET_SEQUENCE_COLUMN])
            writer.writerow(["LIG001", "small_molecule", ASPIRIN, "T1", "MKVLWAALLVTFLAGCAKA"])
            writer.writerow(["LIG001", "small_molecule", ASPIRIN, "T2", "MKVLWAALLVTFLAGCAKB"])
            writer.writerow(["LIG002", "small_molecule", ETHANOL, "T1", "MKVLWAALLVTFLAGCAKA"])

    def tearDown(self):
        (self._cs.STATE_DIR, self._cs.RUN_LEDGER_PATH,
         self._cs.N_CONFORMERS) = self._saved
        self._tmp.cleanup()

    def test_stage_a_writes_one_ensemble_per_unique_ligand(self):
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        run_dir = self.work / "run"
        stats = stage_a_run(run_dir, self.input_csv, generate_conformers=True)

        sdf_dir = run_dir / "consolidated" / "sdf"
        written = sorted(p.name for p in sdf_dir.glob("*.sdf"))
        self.assertEqual(written, ["LIG001.sdf", "LIG002.sdf"],
                         "three rows carry two distinct ligands")
        self.assertTrue((run_dir / "conformers.csv").is_file())
        self.assertEqual(stats["conformers"]["n_ligands"], 2)

    def test_conformer_generation_can_be_turned_off(self):
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        run_dir = self.work / "run-off"
        stats = stage_a_run(run_dir, self.input_csv, generate_conformers=False)

        self.assertNotIn("conformers", stats)
        self.assertFalse((run_dir / "consolidated" / "sdf").exists())
        self.assertFalse((run_dir / "conformers.csv").exists())


if __name__ == "__main__":
    unittest.main()
