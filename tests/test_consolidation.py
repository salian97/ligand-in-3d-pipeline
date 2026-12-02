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


class SourceYamlDeletionTest(unittest.TestCase):
    """cleanup_source_yamls deletes the one input that could regenerate a
    case, so its verification is deliberately paranoid. It must still not
    refuse forever on cases that were never going to have an affinity value.
    """

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.cif = self.work / "model.cif"
        self.cif.write_text("data_fake\nloop_\n")

    def tearDown(self):
        self._tmp.cleanup()

    def _yaml(self, name, *, affinity):
        """A source YAML shaped like yaml_builder's output. A `properties`
        block is present only where Boltz accepts an affinity binder."""
        path = self.work / name
        body = "sequences:\n- protein:\n    id: A\n    sequence: MKVLW\n"
        if affinity:
            body += "- ligand:\n    id: B\n    smiles: CCO\n"
            body += "properties:\n- affinity:\n    binder: B\n"
        else:
            body += "- protein:\n    id: B\n    sequence: GIVEQ\n"
        path.write_text(body)
        return path

    def test_a_case_that_never_asked_for_affinity_may_be_cleaned_up(self):
        from ln3d_pipeline.framework.cleanup_source_yamls import (
            verify_case_complete_for_deletion,
        )
        yaml_path = self._yaml("pp.yaml", affinity=False)
        row = {"case": "0_PROT1_P00001", "cif_path": str(self.cif)}

        ok, reason = verify_case_complete_for_deletion(self.cif, row, yaml_path)
        self.assertTrue(ok, f"protein-protein case wrongly withheld: {reason}")

    def test_a_case_that_asked_for_affinity_still_needs_it(self):
        from ln3d_pipeline.framework.cleanup_source_yamls import (
            verify_case_complete_for_deletion,
        )
        yaml_path = self._yaml("sm.yaml", affinity=True)
        row = {"case": "0_SM1_P00001", "cif_path": str(self.cif)}

        ok, reason = verify_case_complete_for_deletion(self.cif, row, yaml_path)
        self.assertFalse(ok, "a small-molecule case missing affinity must be withheld")
        self.assertIn("affinity", reason)

    def test_an_unreadable_yaml_withholds_rather_than_assumes(self):
        from ln3d_pipeline.framework.cleanup_source_yamls import (
            verify_case_complete_for_deletion,
        )
        missing = self.work / "gone.yaml"
        row = {"case": "0_X_Y", "cif_path": str(self.cif)}

        ok, reason = verify_case_complete_for_deletion(self.cif, row, missing)
        self.assertFalse(ok)
        self.assertIn("yaml", reason.lower())

    def test_without_a_yaml_the_old_strict_rule_still_applies(self):
        """Back-compatible: any other caller passing two arguments keeps the
        stricter behaviour, because refusing to delete is the safe error."""
        from ln3d_pipeline.framework.cleanup_source_yamls import (
            verify_case_complete_for_deletion,
        )
        row = {"case": "0_X_Y", "cif_path": str(self.cif)}
        ok, _ = verify_case_complete_for_deletion(self.cif, row)
        self.assertFalse(ok)

        row.update({"affinity_pred_value": "1.2", "affinity_probability_binary": "0.7"})
        ok, _ = verify_case_complete_for_deletion(self.cif, row)
        self.assertTrue(ok)


class StructureFormatTest(unittest.TestCase):
    """Stage D must collect a backend's output whatever format it is in.

    Boltz-2 writes mmCIF and HADDOCK3 writes PDB. Before Phase 15 the
    collector was named `copy_cifs`, wrote into `consolidated/cif/` and
    hardcoded a `.cif` destination suffix -- so a HADDOCK3 PDB would have
    been copied to `DB00001_P00734.cif` and every reader that picks a parser
    by file extension would then have been handed a PDB claiming to be an
    mmCIF.
    """

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.consolidated = self.work / "consolidated"

    def tearDown(self):
        self._tmp.cleanup()

    def _row(self, pair, suffix, body):
        src = self.work / f"{pair[0]}_{pair[1]}{suffix}"
        src.write_text(body)
        return {"cif_path": str(src)}

    def test_a_pdb_keeps_its_extension(self):
        from ln3d_pipeline.consolidate_and_qa import copy_structures

        pair = ("DB00001", "P00734")
        copied = copy_structures({pair: self._row(pair, ".pdb", "ATOM  \n")}, self.consolidated)
        self.assertTrue(copied[pair].endswith("DB00001_P00734.pdb"))
        self.assertEqual(Path(copied[pair]).read_text(), "ATOM  \n")

    def test_a_cif_keeps_its_extension(self):
        from ln3d_pipeline.consolidate_and_qa import copy_structures

        pair = ("DB00001", "P00734")
        copied = copy_structures({pair: self._row(pair, ".cif", "data_x\n")}, self.consolidated)
        self.assertTrue(copied[pair].endswith("DB00001_P00734.cif"))

    def test_both_formats_land_in_one_directory(self):
        """One place to look, which is the point of renaming it from cif/."""
        from ln3d_pipeline.consolidate_and_qa import copy_structures

        rows = {
            ("DB00001", "P00734"): self._row(("DB00001", "P00734"), ".cif", "data_x\n"),
            ("DB09130", "P01857"): self._row(("DB09130", "P01857"), ".pdb", "ATOM  \n"),
        }
        copy_structures(rows, self.consolidated)
        found = sorted(p.name for p in (self.consolidated / "structures").iterdir())
        self.assertEqual(found, ["DB00001_P00734.cif", "DB09130_P01857.pdb"])

    def test_a_missing_source_is_skipped_rather_than_raised(self):
        """Stage D has to finish and report even when cases are incomplete."""
        from ln3d_pipeline.consolidate_and_qa import copy_structures

        rows = {("DB00001", "P00734"): {"cif_path": str(self.work / "gone.cif")},
                ("DB00002", "P00734"): {"cif_path": ""}}
        self.assertEqual(copy_structures(rows, self.consolidated), {})

    def test_the_old_name_still_works(self):
        """`copy_cifs` is kept as an alias: it is the name any external
        script or notebook written before Phase 15 would be calling."""
        from ln3d_pipeline.consolidate_and_qa import copy_cifs, copy_structures

        self.assertIs(copy_cifs, copy_structures)
