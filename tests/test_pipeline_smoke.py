"""
End-to-end smoke test of Stage A (filter + generate) through Stage D
(consolidate + QA), using a synthetic CSV and hand-built fake farm
directories in place of a real Slurm/Boltz run.

Requires the boltz2_framework submodule to be checked out and this
project's dependencies (see requirements.txt) installed -- run this after
`git submodule update --init` and `pip install -e ./boltz2_framework`,
inside this project's venv:

    python -m unittest tests.test_pipeline_smoke -v
"""

import csv
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import config.cluster_settings as cs


class PipelineSmokeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)

        # Redirect cross-run state to a throwaway location for this test.
        self._orig_state_dir = cs.STATE_DIR
        self._orig_ledger_path = cs.RUN_LEDGER_PATH
        self._orig_max_len = cs.MAX_PROTEIN_LENGTH
        cs.STATE_DIR = self.work / "state"
        cs.RUN_LEDGER_PATH = cs.STATE_DIR / "run_ledger.csv"
        cs.MAX_PROTEIN_LENGTH = 50

        self.run_dir = self.work / "test-run"
        self.input_csv = self.work / "input.csv"
        with open(self.input_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["UniProt ID", "Protein Sequence", "DrugBank ID", "Drug SMILES"])
            writer.writerows([
                ("P00001", "MKVLWAALLVTFLAGCAKAKAVLVPVLYLLVCAAGL", "DB00001", "CC(=O)Oc1ccccc1C(=O)O"),  # valid
                ("P00002", "MKV.LWAALLVTFLAGCAKAKAV", "DB00002", "CC(=O)Oc1ccccc1C(=O)O"),                # period
                ("P00003", "M" * 60, "DB00003", "CC(=O)Oc1ccccc1C(=O)O"),                                 # too long
                ("P00004", "MKVLWAALLVTFLAGCAKAKAVLVPVLYLLVCAAGL", "DB00004", "not_a_valid_smiles!!!"),   # bad smiles
                ("P00005", "MKVLWAALLVTFLAGCAKAKAVLVPVLYLLVCAAGL", "DB00005", "C1=CC=CC=C1"),             # valid
            ])

    def tearDown(self):
        cs.STATE_DIR = self._orig_state_dir
        cs.RUN_LEDGER_PATH = self._orig_ledger_path
        cs.MAX_PROTEIN_LENGTH = self._orig_max_len
        self._tmp.cleanup()

    def test_stage_a_filters_and_generates(self):
        from drugbank_pipeline.generate_yamls import run as stage_a_run

        stats = stage_a_run(self.run_dir, self.input_csv)

        self.assertEqual(stats["total_files"], 2)
        self.assertEqual(stats["n_filtered_out"], 3)
        self.assertTrue((self.run_dir / "stage_a.SUCCESS").exists())

        with open(self.run_dir / "filtered_out.csv") as f:
            reasons = {row["reason"] for row in csv.DictReader(f)}
        self.assertIn("protein sequence contains '.'", reasons)
        self.assertTrue(any("longer than" in r for r in reasons))
        self.assertTrue(any("RDKit" in r for r in reasons))

    def test_schema_round_trips_generated_filenames(self):
        from drugbank_pipeline.generate_yamls import run as stage_a_run
        from drugbank_pipeline.schema import parse_case_stem

        stage_a_run(self.run_dir, self.input_csv)
        yaml_root = self.run_dir / "yamls"
        stems = [p.stem for p in yaml_root.glob("*/*.yaml")]
        self.assertEqual(len(stems), 2)
        pairs = {parse_case_stem(s).pair for s in stems}
        self.assertEqual(pairs, {("DB00001", "P00001"), ("DB00005", "P00005")})

    def test_retry_policy_decisions(self):
        from config.retry_policy import Decision, decide

        self.assertEqual(decide("OK"), Decision.SUCCESS)
        self.assertEqual(decide("BAD_INPUT"), Decision.PERMANENT_FAIL)
        self.assertEqual(decide("OOM"), Decision.RETRY_BUMPED_MEMORY)
        self.assertEqual(
            decide("OOM", already_retried_with_bumped_memory=True), Decision.PERMANENT_FAIL
        )
        self.assertEqual(decide("DISK_QUOTA"), Decision.RETRY)
        with self.assertRaises(ValueError):
            decide("NOT_A_REAL_REASON")

    def test_stage_d_consolidates_and_reports_qa(self):
        from drugbank_pipeline import orchestration_state as state_mod
        from drugbank_pipeline.consolidate_and_qa import (
            copy_cifs, merge_across_farms, results_by_pair, write_final_results, write_qa_report,
        )
        from drugbank_pipeline.generate_yamls import run as stage_a_run

        stage_a_run(self.run_dir, self.input_csv)

        farm_dir = self.run_dir / "round_1" / "boltz2_farm"
        (farm_dir / "RESULTS").mkdir(parents=True)
        fake_cif = self.work / "fake.cif"
        fake_cif.write_text("data_fake\n")
        with open(farm_dir / "RESULTS" / "results.1_1.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["case", "cif_path", "affinity_pred_value"])
            writer.writerow(["0_DB00001_P00001_P", str(fake_cif), "1.23"])

        state = state_mod.init(self.run_dir, run_id="test-run", max_rounds=4)
        state_mod.append_round(self.run_dir, state, round_num=1, farm_dirs=[str(farm_dir)], job_ids=["1"], n_cases=2)
        state_mod.record_permanent_fails(self.run_dir, state, [{
            "pair_key": "DB00005_P00005", "drugbank_id": "DB00005", "uniprot_id": "P00005",
            "status": "PERMANENT_FAIL_BAD_INPUT", "reason": "BAD_INPUT", "round": 1,
        }])
        state_mod.finalize(self.run_dir, state, final_status="DONE_WITH_FAILURES")

        by_pair = results_by_pair(merge_across_farms(self.run_dir))
        cif_paths = copy_cifs(by_pair, self.run_dir / "consolidated")
        self.assertIn(("DB00001", "P00001"), cif_paths)

        write_final_results(self.run_dir, by_pair, cif_paths, self.run_dir / "consolidated" / "final_results.csv")
        write_qa_report(self.run_dir, by_pair, cif_paths, state, self.run_dir / "consolidated" / "qa_report.csv")

        with open(self.run_dir / "consolidated" / "qa_report.csv") as f:
            statuses = {(r["DrugBank ID"], r["UniProt ID"]): r["status"] for r in csv.DictReader(f)}
        self.assertEqual(statuses[("DB00001", "P00001")], "SUCCESS")
        self.assertEqual(statuses[("DB00002", "P00002")], "FILTERED_OUT")
        self.assertEqual(statuses[("DB00005", "P00005")], "PERMANENT_FAIL_BAD_INPUT")

    def test_dry_run_uploader_is_idempotent_via_registry(self):
        from drugbank_pipeline.run_ledger import UploadRegistry
        from drugbank_pipeline.uploader.dry_run import DryRunUploader

        uploader = DryRunUploader(self.work / "would_upload.csv")
        self.assertTrue(uploader.healthcheck())
        result = uploader.upload(self.work / "fake.cif", {"DrugBank ID": "DB1", "UniProt ID": "P1"})
        self.assertTrue(result.success)

        registry = UploadRegistry(self.work / "uploaded_registry.csv")
        self.assertFalse(registry.is_uploaded("DB1", "P1"))
        registry.set("DB1", "P1", remote_id=result.remote_id, uploaded_at="now", status="SUCCESS", run_id="test")
        registry.save()

        reloaded = UploadRegistry(self.work / "uploaded_registry.csv")
        self.assertTrue(reloaded.is_uploaded("DB1", "P1"))


if __name__ == "__main__":
    unittest.main()
