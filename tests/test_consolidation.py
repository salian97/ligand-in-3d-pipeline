"""
Tests for consolidate_case_result's readiness contract: when one case's
Boltz-2 output is complete enough to record and clean up.

Run from the repository root, inside this project's venv:

    python -m unittest tests.test_consolidation -v
"""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline.framework.consolidate_case_result import consolidate_one


class ConsolidationReadinessTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _fake_case(self, stem, *, affinity, affinity_done):
        """A finished boltz case on disk: structure, confidence, and the
        record whose "affinity" key says whether an affinity pass is coming."""
        out_dir = self.work / "out"
        batch = out_dir / "boltz_results_000"
        pred = batch / "predictions" / stem
        pred.mkdir(parents=True, exist_ok=True)
        (pred / f"{stem}_model_0.cif").write_text("data_fake\n")
        (pred / f"confidence_{stem}_model_0.json").write_text(
            json.dumps({"confidence_score": 0.9, "ptm": 0.8})
        )
        records = batch / "processed" / "records"
        records.mkdir(parents=True, exist_ok=True)
        (records / f"{stem}.json").write_text(json.dumps({
            "id": stem,
            "affinity": {"chain_id": 1, "mw": 180.2} if affinity else None,
        }))
        if affinity:
            (pred / f"pre_affinity_{stem}.npz").write_bytes(b"")
            if affinity_done:
                (pred / f"affinity_{stem}.json").write_text(
                    json.dumps({"affinity_pred_value": 1.5,
                                 "affinity_probability_binary": 0.7})
                )
        return out_dir

    def test_a_case_that_never_gets_affinity_still_consolidates(self):
        """Boltz predicts affinity for small-molecule ligands only, so a
        protein-protein case produces no affinity_*.json ever. Waiting for one
        stranded such a case as PERMANENT_FAIL_MAX_ROUNDS with a good
        structure sitting on disk."""
        stem = "0_P11540_P00648_P"
        out_dir = self._fake_case(stem, affinity=False, affinity_done=False)
        results = self.work / "RESULTS" / "results.1.csv"

        self.assertEqual(consolidate_one(out_dir, "000", stem, results), 0)
        with open(results) as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["case"] for r in rows], [stem])
        self.assertEqual(rows[0]["affinity_pred_value"], "")

    def test_a_case_still_awaiting_its_affinity_is_left_alone(self):
        """The opposite case must keep working: a small-molecule case whose
        affinity pass has not run yet is not ready, and nothing may be
        deleted -- boltz needs pre_affinity_*.npz to compute it later."""
        stem = "0_CID2244_P23219_P"
        out_dir = self._fake_case(stem, affinity=True, affinity_done=False)
        results = self.work / "RESULTS" / "results.1.csv"

        self.assertEqual(consolidate_one(out_dir, "000", stem, results), 1)
        self.assertFalse(results.exists())
        pred = out_dir / "boltz_results_000" / "predictions" / stem
        self.assertTrue((pred / f"pre_affinity_{stem}.npz").is_file())

        # Once affinity lands, the same case consolidates.
        self._fake_case(stem, affinity=True, affinity_done=True)
        self.assertEqual(consolidate_one(out_dir, "000", stem, results), 0)
        with open(results) as f:
            self.assertEqual(next(csv.DictReader(f))["affinity_pred_value"], "1.5")

    def test_an_already_consolidated_case_is_not_consolidated_twice(self):
        """Consolidation deletes the record as its last step, so a structure
        with no record has already been counted; appending another row would
        double-count it."""
        stem = "0_P11540_P00648_P"
        out_dir = self._fake_case(stem, affinity=False, affinity_done=False)
        results = self.work / "RESULTS" / "results.1.csv"

        self.assertEqual(consolidate_one(out_dir, "000", stem, results), 0)
        self.assertEqual(consolidate_one(out_dir, "000", stem, results), 1)
        with open(results) as f:
            self.assertEqual(len(list(csv.DictReader(f))), 1)


if __name__ == "__main__":
    unittest.main()
