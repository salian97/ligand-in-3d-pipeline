"""
Tests for the validation stage (ln3d_pipeline.validate).

Deliberately built on fake validators rather than the real PoseBusters,
DockQ and PRODIGY. What is under test here is the stage's contract -- every
structure accounted for, a declining tool distinguished from a failing one,
one bad structure not ending the run -- and that contract should hold whether
or not the optional extras happen to be installed.

The real tools are exercised separately, against actual Boltz-2 output; see
the connector docstrings for what was verified and how.
"""

import csv
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline import validate as validation_stage
from ln3d_pipeline.connectors import VALIDATORS
from ln3d_pipeline.connectors.base import Availability, ValidationSkipped, Validator
from ln3d_pipeline.connectors.validators import capri_class
from ln3d_pipeline.schema import (
    LIGAND_ID_COLUMN,
    LIGAND_TYPE_COLUMN,
    TARGET_ID_COLUMN,
)


class _Fake(Validator):
    """A validator whose behaviour each test chooses."""

    def __init__(self, name, columns, ligand_types=(), behaviour="ok", installed=True):
        self.name = name
        self.columns = columns
        self.ligand_types = ligand_types
        self._behaviour = behaviour
        self._installed = installed

    def availability(self):
        return Availability(name=self.name, installed=self._installed, version="1.0")

    def validate(self, structure_path, row):
        if self._behaviour == "skip":
            raise ValidationSkipped("nothing to assess here")
        if self._behaviour == "boom":
            raise RuntimeError("the tool fell over")
        return {column: "1.0" for column in self.columns}


class CapriClassTest(unittest.TestCase):
    def test_the_bands_match_the_capri_thresholds(self):
        self.assertEqual(capri_class(0.95), "High")
        self.assertEqual(capri_class(0.80), "High")
        self.assertEqual(capri_class(0.60), "Medium")
        self.assertEqual(capri_class(0.49), "Medium")
        self.assertEqual(capri_class(0.30), "Acceptable")
        self.assertEqual(capri_class(0.23), "Acceptable")
        self.assertEqual(capri_class(0.10), "Incorrect")
        self.assertEqual(capri_class(0.0), "Incorrect")


class StageTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.run_dir = self.work / "run"
        (self.run_dir / "consolidated").mkdir(parents=True)
        self._saved = dict(VALIDATORS)

        self.structure = self.work / "model.cif"
        self.structure.write_text("data_fake\n")

    def tearDown(self):
        VALIDATORS.clear()
        VALIDATORS.update(self._saved)
        self._tmp.cleanup()

    def _final_results(self, rows):
        path = self.run_dir / "consolidated" / "final_results.csv"
        with open(path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([LIGAND_ID_COLUMN, TARGET_ID_COLUMN, LIGAND_TYPE_COLUMN, "cif_path"])
            for ligand, target, kind in rows:
                writer.writerow([ligand, target, kind, str(self.structure)])
        return path

    def _rows(self):
        with open(self.run_dir / "consolidated" / "validation.csv") as handle:
            return list(csv.DictReader(handle))

    def test_every_structure_gets_a_row_even_when_nothing_applies(self):
        """The same contract as the rest of the pipeline: produced or
        explained, never silently absent."""
        VALIDATORS.clear()
        VALIDATORS["smonly"] = _Fake("smonly", ("score",), ligand_types=("small_molecule",))
        self._final_results([("L1", "T1", "protein"), ("L2", "T2", "small_molecule")])

        stats = validation_stage.run(self.run_dir, workers=1)

        rows = self._rows()
        self.assertEqual(stats["n_structures"], 2)
        self.assertEqual([r[LIGAND_ID_COLUMN] for r in rows], ["L1", "L2"])
        self.assertEqual(rows[0]["validators_run"], "", "does not apply to a protein")
        self.assertEqual(rows[1]["validators_run"], "smonly")

    def test_a_validator_that_declines_is_not_counted_as_having_run(self):
        """DockQ without a reference has not failed -- it has correctly
        declined. Counting it as run would present a column of blanks as a
        column of measurements."""
        VALIDATORS.clear()
        VALIDATORS["declines"] = _Fake("declines", ("score",), behaviour="skip")
        self._final_results([("L1", "T1", "protein")])

        stats = validation_stage.run(self.run_dir, workers=1)

        row = self._rows()[0]
        self.assertEqual(row["validators_run"], "")
        self.assertIn("nothing to assess", row["notes"])
        self.assertEqual(row["score"], "")
        self.assertEqual(stats["by_validator"]["declines"], 0)

    def test_one_failing_structure_does_not_end_the_stage(self):
        VALIDATORS.clear()
        VALIDATORS["boom"] = _Fake("boom", ("score",), behaviour="boom")
        VALIDATORS["fine"] = _Fake("fine", ("other",))
        self._final_results([("L1", "T1", "protein")])

        validation_stage.run(self.run_dir, workers=1)

        row = self._rows()[0]
        self.assertIn("RuntimeError", row["notes"])
        self.assertEqual(row["validators_run"], "fine", "the other tool still ran")
        self.assertEqual(row["other"], "1.0")

    def test_an_uninstalled_tool_is_reported_not_crashed_on(self):
        VALIDATORS.clear()
        VALIDATORS["absent"] = _Fake("absent", ("score",), installed=False)
        self._final_results([("L1", "T1", "protein")])

        validation_stage.run(self.run_dir, workers=1)

        self.assertIn("not installed", self._rows()[0]["notes"])

    def test_a_structure_that_cannot_be_opened_is_reported_not_dropped(self):
        """A row with a structure column that resolves to nothing is an
        anomaly worth seeing. Dropping it silently -- which is what this did
        while every structure was a loose file -- makes a case that reached
        final_results.csv vanish from validation.csv with no indication why,
        and an aggregated run whose container went missing would lose its
        whole validation stage that way rather than one row."""
        path = self._final_results([("L1", "T1", "protein")])
        text = path.read_text().replace(str(self.structure), "/nowhere/missing.cif")
        path.write_text(text)

        stats = validation_stage.run(self.run_dir, workers=1)
        self.assertEqual(stats["n_structures"], 1)
        self.assertIn("structure unavailable", self._rows()[0]["notes"])
        self.assertEqual(self._rows()[0]["validators_run"], "")

    def test_a_row_with_no_structure_at_all_is_skipped(self):
        """The other half: an input row that never produced a structure has
        an empty column and is simply not a validation subject."""
        path = self._final_results([("L1", "T1", "protein")])
        text = path.read_text().replace(str(self.structure), "")
        path.write_text(text)

        stats = validation_stage.run(self.run_dir, workers=1)
        self.assertEqual(stats["n_structures"], 0)

    def test_a_subset_of_tools_can_be_chosen(self):
        VALIDATORS.clear()
        VALIDATORS["a"] = _Fake("a", ("col_a",))
        VALIDATORS["b"] = _Fake("b", ("col_b",))
        self._final_results([("L1", "T1", "protein")])

        validation_stage.run(self.run_dir, tools=["a"], workers=1)

        row = self._rows()[0]
        self.assertEqual(row["validators_run"], "a")
        self.assertNotIn("col_b", row, "an unselected tool contributes no column")

    def test_an_unknown_tool_name_is_refused(self):
        self._final_results([("L1", "T1", "protein")])
        with self.assertRaises(ValueError) as caught:
            validation_stage.run(self.run_dir, tools=["nope"], workers=1)
        self.assertIn("nope", str(caught.exception))

    def test_running_before_stage_d_says_so(self):
        with self.assertRaises(FileNotFoundError) as caught:
            validation_stage.run(self.run_dir, workers=1)
        self.assertIn("Stage D", str(caught.exception))


class ReferenceLookupTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.refs = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_reference_is_found_by_either_extension(self):
        (self.refs / "L1_T1.cif").write_text("x")
        (self.refs / "L2_T2.pdb").write_text("x")
        self.assertTrue(validation_stage.find_reference(self.refs, "L1", "T1").endswith(".cif"))
        self.assertTrue(validation_stage.find_reference(self.refs, "L2", "T2").endswith(".pdb"))

    def test_no_reference_directory_means_no_reference(self):
        self.assertEqual(validation_stage.find_reference(None, "L1", "T1"), "")
        self.assertEqual(validation_stage.find_reference(self.refs, "L9", "T9"), "")


class WorkerCountTest(unittest.TestCase):
    def setUp(self):
        self._saved = os.environ.get("SLURM_CPUS_PER_TASK")

    def tearDown(self):
        if self._saved is None:
            os.environ.pop("SLURM_CPUS_PER_TASK", None)
        else:
            os.environ["SLURM_CPUS_PER_TASK"] = self._saved

    def test_it_follows_the_slurm_allocation(self):
        os.environ["SLURM_CPUS_PER_TASK"] = "8"
        self.assertEqual(validation_stage.worker_count(), 8)

    def test_outside_a_job_it_stays_single_process(self):
        os.environ.pop("SLURM_CPUS_PER_TASK", None)
        self.assertEqual(validation_stage.worker_count(), 1)


if __name__ == "__main__":
    unittest.main()
