"""
End-to-end smoke test of Stage A (filter + generate) through Stage D
(consolidate + QA), using a synthetic CSV and hand-built fake farm
directories in place of a real Slurm/Boltz run.

Requires this project's dependencies (see requirements.txt) installed.
Run from the repository root, inside this project's venv:

    python -m unittest tests.test_pipeline_smoke -v
"""

import csv
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import ln3d_pipeline.config.cluster_settings as cs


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
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        stats = stage_a_run(self.run_dir, self.input_csv)

        self.assertEqual(stats["total_files"], 2)
        self.assertEqual(stats["n_filtered_out"], 3)
        self.assertTrue((self.run_dir / "stage_a.SUCCESS").exists())

        with open(self.run_dir / "filtered_out.csv") as f:
            reasons = {row["reason"] for row in csv.DictReader(f)}
        self.assertIn("protein sequence contains '.'", reasons)
        self.assertTrue(any("longer than" in r for r in reasons))
        self.assertTrue(any("RDKit" in r for r in reasons))

    def test_a_run_records_how_it_was_configured(self):
        """Written as a config file, not a log line: the question asked of a
        finished run is "do that again", and LN3DP_CONFIG replacing the
        ambient files is what lets this answer it on another machine."""
        import tomllib
        from ln3d_pipeline.config import sources
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        stage_a_run(self.run_dir, self.input_csv)

        record = self.run_dir / sources.RUN_RECORD_FILENAME
        self.assertTrue(record.exists())
        values = tomllib.loads(record.read_text())
        self.assertEqual(values["cpus_per_task"], cs.CPUS_PER_TASK)
        self.assertEqual(values["slurm_account"], cs.SLURM_ACCOUNT)
        self.assertIn(self.run_dir.name, record.read_text())

    def test_the_record_survives_a_stage_that_fails(self):
        """Written before the work rather than beside stage_a_stats.json at
        the end, because "how was this configured" is asked when a run went
        wrong, which is exactly when the end is never reached."""
        from ln3d_pipeline.config import sources
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        doomed = self.work / "all-too-long.csv"
        with open(doomed, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["UniProt ID", "Protein Sequence", "DrugBank ID", "Drug SMILES"])
            writer.writerow(["P90000", "M" * 60, "DB90000", "CCO"])

        with self.assertRaises(RuntimeError):
            stage_a_run(self.run_dir, doomed)

        self.assertTrue((self.run_dir / sources.RUN_RECORD_FILENAME).exists())
        self.assertFalse((self.run_dir / "stage_a.SUCCESS").exists())

    def test_an_input_filtered_down_to_nothing_says_so(self):
        """`DataProcessor` defines __len__, so an empty frame is falsy and
        the old truthiness guard reported "Must call load_data() first" --
        untrue, and pointing at the wrong half of the pipeline.

        Cost real time on 2026-12-09: a 40-row GPU test failed Stage A with
        that message because every pair was already settled in the ledger,
        and filtered_out.csv sat beside it holding the actual answer.
        """
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        everything_too_long = self.work / "long.csv"
        with open(everything_too_long, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["UniProt ID", "Protein Sequence", "DrugBank ID", "Drug SMILES"])
            for i in range(3):
                writer.writerow([f"P9000{i}", "M" * 60, f"DB9000{i}", "CCO"])

        with self.assertRaises(RuntimeError) as caught:
            stage_a_run(self.run_dir, everything_too_long)

        message = str(caught.exception)
        self.assertIn("filtered_out.csv", message)
        self.assertNotIn("load_data", message)

    def test_the_case_manifest_names_exactly_what_was_written(self):
        """A case's filename carries a running count of every file written
        before it, so nothing can re-derive one batch's names in isolation.
        The manifest is that ordering written down, and it is only worth
        anything if it agrees with the directory exactly."""
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        stage_a_run(self.run_dir, self.input_csv)

        with open(self.run_dir / "case_manifest.csv", newline="") as f:
            manifest = list(csv.DictReader(f))
        on_disk = sorted(p.stem for p in (self.run_dir / "yamls").rglob("*.yaml"))

        self.assertEqual(sorted(m["case_stem"] for m in manifest), on_disk)
        for entry in manifest:
            self.assertTrue(
                (self.run_dir / "yamls" / entry["subdir_code"] /
                 f"{entry['case_stem']}.yaml").is_file(),
                f"{entry['case_stem']} is not in subdir {entry['subdir_code']}",
            )

    def test_manifest_row_indices_point_into_input_csv_after_filtering(self):
        """The regression that matters. The index was first stamped on the
        *filtered* frame, which numbers surviving rows 0..n -- so every case
        after the first dropped row pointed at the wrong input, and a farm
        job rebuilding its YAMLs from it would have folded the wrong
        sequences while looking entirely healthy.

        This fixture has five rows of which three are filtered out, and the
        two survivors are the first and the last, so a frame-relative index
        would say 0 and 1 where input.csv says 0 and 4."""
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        stage_a_run(self.run_dir, self.input_csv)

        with open(self.run_dir / "input.csv", newline="") as f:
            input_rows = list(csv.DictReader(f))
        with open(self.run_dir / "case_manifest.csv", newline="") as f:
            manifest = list(csv.DictReader(f))

        self.assertEqual(len(manifest), 2)
        self.assertEqual(sorted(int(m["row_index"]) for m in manifest), [0, 4])
        for entry in manifest:
            row = input_rows[int(entry["row_index"])]
            self.assertIn(
                f'_{row["Ligand ID"]}_{row["Target ID"]}', entry["case_stem"],
                f'{entry["case_stem"]} does not come from input.csv row {entry["row_index"]}',
            )

    def test_materialising_stage_a_writes_no_yamls_but_the_same_plan(self):
        """With inputs rebuilt per batch, Stage A records rather than writes.

        protein_chains.csv has to survive that: it is what MSA precompute
        works from, and it is populated as a side effect of building each
        case. Skipping the *write* while still building every case is what
        keeps it correct -- and is also what keeps a row that cannot produce
        a valid case being reported now rather than inside a farm job.
        """
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        self._orig_materialize = cs.MATERIALIZE_INPUTS
        cs.MATERIALIZE_INPUTS = True
        try:
            stats = stage_a_run(self.run_dir, self.input_csv)
        finally:
            cs.MATERIALIZE_INPUTS = self._orig_materialize

        self.assertEqual(stats["total_files"], 2, "the plan is unchanged")
        self.assertEqual(list((self.run_dir / "yamls").rglob("*.yaml")), [])

        with open(self.run_dir / "case_manifest.csv", newline="") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 2)
        with open(self.run_dir / "protein_chains.csv", newline="") as f:
            chains = list(csv.DictReader(f))
        self.assertTrue(chains, "MSA precompute would have nothing to work from")
        self.assertTrue(all(row["sequence"] for row in chains))

    def test_legacy_drugbank_headings_are_accepted(self):
        """The fixture CSV deliberately uses the old DrugBank-era headings, so
        this asserts a file written for the previous pipeline still runs and
        is rewritten under the canonical names."""
        # Note the fixture's source order is UniProt ID, Protein Sequence,
        # DrugBank ID, Drug SMILES -- target before ligand. input.csv comes
        # back ligand-first, because the parser imposes the schema's order
        # rather than the source's; that is what makes the same database
        # produce the same input.csv whichever format it arrived in.
        from ln3d_pipeline.generate_yamls import run as stage_a_run
        from ln3d_pipeline.schema import canonical_heading

        stage_a_run(self.run_dir, self.input_csv)

        with open(self.run_dir / "input.csv") as f:
            headings = next(csv.reader(f))
        self.assertEqual(
            headings,
            ["Ligand ID", "Ligand Type", "Ligand SMILES", "Target ID", "Target Sequence"],
        )
        # Ligand Type was not in the input file at all: Stage A resolved it
        # from the SMILES each row carries and recorded the decision.
        with open(self.run_dir / "input.csv") as f:
            self.assertTrue(
                all(r["Ligand Type"] == "small_molecule" for r in csv.DictReader(f))
            )

        # Spelling of a heading should not matter: case, spaces, underscores
        # and hyphens all fold away, which is what lets JSON and XML inputs
        # use keys that cannot contain spaces.
        for spelling in ("Ligand ID", "ligand_id", "LIGAND-ID", "DrugBank ID"):
            self.assertEqual(canonical_heading(spelling), "Ligand ID")
        self.assertIsNone(canonical_heading("Some Source Specific Column"))

    def test_every_input_row_is_either_generated_or_explained(self):
        """Stage A must account for every input row. A ligand given as a CCD
        code or a sequence is now modelled rather than dropped; one that gives
        no representation at all still has to leave a reason behind."""
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        db = self.work / "mixed.csv"
        with open(db, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Ligand ID", "Ligand SMILES", "Ligand CCD",
                             "Ligand Sequence", "Ligand Type",
                             "Target ID", "Target Sequence"])
            writer.writerows([
                ("LIG001", "CC(=O)Oc1ccccc1C(=O)O", "", "", "", "P00001", "MKVLWAALLVTFLAGCAKAK"),
                ("LIG002", "", "HEM", "", "", "P00002", "MKVLWAALLVTFLAGCAKAK"),
                ("LIG003", "", "", "GIVEQCCTSICSLYQLENYCN", "protein", "P00003", "MKVLWAALLVTFLAGCAKAK"),
                ("LIG004", "", "", "", "", "P00004", "MKVLWAALLVTFLAGCAKAK"),
            ])

        stats = stage_a_run(self.run_dir, db)

        with open(self.run_dir / "filtered_out.csv") as f:
            dropped = list(csv.DictReader(f))
        self.assertEqual(
            stats["total_files"] + len(dropped), 4,
            "every input row must end up either generated or explained",
        )
        # The SMILES, CCD and protein-sequence rows are all modellable now.
        self.assertEqual(stats["total_files"], 3)
        # Only the row that gives no ligand at all is dropped.
        self.assertEqual([d["Ligand ID"] for d in dropped], ["LIG004"])

    def test_a_protein_protein_case_reaches_disk_with_no_affinity_block(self):
        """The end-to-end counterpart to the golden tests in
        test_yaml_builder: a protein ligand must arrive on disk as a second
        protein chain, carrying no affinity block. Boltz accepts an affinity
        binder only for a `ligand` chain and errors on anything else, and a
        case that asks for one anyway fails late, inside the farm."""
        import yaml as pyyaml
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        db = self.work / "complexes.csv"
        with open(db, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Ligand ID", "Ligand SMILES", "Ligand Sequence",
                             "Ligand Type", "Target ID", "Target Sequence"])
            writer.writerows([
                ("SMALL1", "CC(=O)Oc1ccccc1C(=O)O", "", "small_molecule",
                 "P00001", "MKVLWAALLVTFLAGCAKAK"),
                ("PART1", "", "GIVEQCCTSICSLYQLENYCN", "protein",
                 "P00002", "MKVLWAALLVTFLAGCAKAK"),
            ])

        stage_a_run(self.run_dir, db, generate_conformers=False)

        cases = {}
        for path in (self.run_dir / "yamls").rglob("*.yaml"):
            cases[path.stem] = pyyaml.safe_load(path.read_text())
        self.assertEqual(len(cases), 2)

        protein_case = next(c for stem, c in cases.items() if "PART1" in stem)
        small_case = next(c for stem, c in cases.items() if "SMALL1" in stem)

        entity_keys = [next(iter(entity)) for entity in protein_case["sequences"]]
        self.assertEqual(entity_keys, ["protein", "protein"],
                         "a protein ligand is a second protein chain")
        self.assertNotIn("properties", protein_case,
                         "Boltz rejects an affinity binder that is not a ligand chain")

        self.assertEqual(
            [next(iter(e)) for e in small_case["sequences"]], ["protein", "ligand"]
        )
        self.assertEqual(small_case["properties"], [{"affinity": {"binder": "B"}}],
                         "a small-molecule case still asks for affinity")

    def test_ligand_type_is_inferred_but_can_be_overridden(self):
        from ln3d_pipeline.schema import LigandType, infer_ligand_type

        self.assertEqual(
            infer_ligand_type({"Ligand SMILES": "CCO"}), LigandType.SMALL_MOLECULE
        )
        self.assertEqual(
            infer_ligand_type({"Ligand Sequence": "MKVLWAALLVTFLAGCAKA"}), LigandType.PROTEIN
        )
        self.assertEqual(
            infer_ligand_type({"Ligand Sequence": "ACGTACGTACGTACGT"}), LigandType.DNA
        )
        self.assertEqual(
            infer_ligand_type({"Ligand Sequence": "ACGUACGUACGUACGU"}), LigandType.RNA
        )
        # An antibody is indistinguishable from a protein drug by inspection,
        # and routes to a different tool, so it has to be declared.
        self.assertEqual(
            infer_ligand_type(
                {"Ligand Type": "antibody", "Ligand Sequence": "MKVLWAALLVTFLAGCAKA"}
            ),
            LigandType.ANTIBODY,
        )
        # An explicit type wins over what inference would have guessed.
        self.assertEqual(
            infer_ligand_type({"Ligand Type": "protein", "Ligand SMILES": "CCO"}),
            LigandType.PROTEIN,
        )
        with self.assertRaises(ValueError):
            infer_ligand_type({"Ligand Type": "nonsense", "Ligand SMILES": "CCO"})
        with self.assertRaises(ValueError):
            infer_ligand_type({"Ligand ID": "DB00001"})

    def test_schema_round_trips_generated_filenames(self):
        from ln3d_pipeline.generate_yamls import run as stage_a_run
        from ln3d_pipeline.schema import parse_case_stem

        stage_a_run(self.run_dir, self.input_csv)
        yaml_root = self.run_dir / "yamls"
        stems = [p.stem for p in yaml_root.glob("*/*.yaml")]
        self.assertEqual(len(stems), 2)
        pairs = {parse_case_stem(s).pair for s in stems}
        self.assertEqual(pairs, {("DB00001", "P00001"), ("DB00005", "P00005")})

    def test_retry_policy_decisions(self):
        from ln3d_pipeline.config.retry_policy import Decision, decide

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
        from ln3d_pipeline import orchestration_state as state_mod
        from ln3d_pipeline.consolidate_and_qa import (
            copy_cifs, merge_across_farms, results_by_pair, write_final_results, write_qa_report,
        )
        from ln3d_pipeline.generate_yamls import run as stage_a_run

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
            "pair_key": "DB00005_P00005", "ligand_id": "DB00005", "target_id": "P00005",
            "status": "PERMANENT_FAIL_BAD_INPUT", "reason": "BAD_INPUT", "round": 1,
        }])
        state_mod.finalize(self.run_dir, state, final_status="DONE_WITH_FAILURES")

        by_pair = results_by_pair(merge_across_farms(self.run_dir))
        cif_paths = copy_cifs(by_pair, self.run_dir / "consolidated")
        self.assertIn(("DB00001", "P00001"), cif_paths)

        write_final_results(self.run_dir, by_pair, cif_paths, self.run_dir / "consolidated" / "final_results.csv")
        write_qa_report(self.run_dir, by_pair, cif_paths, state, self.run_dir / "consolidated" / "qa_report.csv")

        with open(self.run_dir / "consolidated" / "qa_report.csv") as f:
            statuses = {(r["Ligand ID"], r["Target ID"]): r["status"] for r in csv.DictReader(f)}
        self.assertEqual(statuses[("DB00001", "P00001")], "SUCCESS")
        self.assertEqual(statuses[("DB00002", "P00002")], "FILTERED_OUT")
        self.assertEqual(statuses[("DB00005", "P00005")], "PERMANENT_FAIL_BAD_INPUT")

    def test_retry_round_excludes_already_consolidated_cases(self):
        """A retry must re-run only the cases still outstanding.

        Re-running a case whose results were already consolidated makes boltz
        re-process it, put it back in the manifest, and then try the affinity
        pass against a pre_affinity npz that consolidation deleted -- which
        kills the whole batch, including the cases that genuinely needed it.
        """
        from ln3d_pipeline.orchestrate import (
            consolidated_stems, materialize_retry_subdir, outstanding_cases,
        )

        # A batch of three cases, of which the first two finished and were
        # consolidated before the batch was killed.
        subdir = self.run_dir / "yamls" / "000"
        subdir.mkdir(parents=True)
        stems = ["0_DB00001_P00001_P", "1_DB00002_P00001", "2_DB00003_P00001"]
        for stem in stems:
            (subdir / f"{stem}.yaml").write_text("sequences: []\n")

        farm_dir = self.run_dir / "round_1" / "boltz2_farm"
        (farm_dir / "RESULTS").mkdir(parents=True)
        with open(farm_dir / "RESULTS" / "results.1_1.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["case", "cif_path", "affinity_pred_value"])
            for stem in stems[:2]:
                writer.writerow([stem, "/nowhere/fake.cif", "1.23"])

        done = consolidated_stems({"rounds": [{"farm_dirs": [str(farm_dir)]}]})
        self.assertEqual(done, set(stems[:2]))

        cases = [{"subdir": str(subdir), "reason": "TIMEOUT_OR_KILLED"}]
        remaining = outstanding_cases(cases, done)
        self.assertEqual([p.stem for p in remaining[0]["pending"]], [stems[2]])

        # A batch whose every case is already consolidated has nothing to re-run.
        self.assertEqual(outstanding_cases(cases, set(stems)), [])

        retry_root = self.run_dir / "round_2" / "retry_yamls"
        dest = Path(materialize_retry_subdir(str(subdir), retry_root, remaining[0]["pending"]))
        # Same basename, so boltz_results_<name> and --subdir-name still line up.
        self.assertEqual(dest.name, subdir.name)
        self.assertEqual([p.stem for p in dest.glob("*.yaml")], [stems[2]])
        # The originals stay put; only the copy is pruned.
        self.assertEqual(len(list(subdir.glob("*.yaml"))), 3)

    def test_qa_report_surfaces_cases_skipped_inside_a_successful_batch(self):
        """boltz can skip one case and still exit 0 for the batch, so Stage C
        never sees a failure. Without reading the skip logs the pair would end
        up as UNRESOLVED with no explanation."""
        from ln3d_pipeline import orchestration_state as state_mod
        from ln3d_pipeline.consolidate_and_qa import write_qa_report
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        stage_a_run(self.run_dir, self.input_csv)

        farm_dir = self.run_dir / "round_1" / "boltz2_farm"
        (farm_dir / "RESULTS").mkdir(parents=True)
        (farm_dir / "RESULTS" / "skipped.1_1.log").write_text(
            "0_DB00001_P00001_P\tno_output_or_parse_error\n"
        )

        state = state_mod.init(self.run_dir, run_id="test-run", max_rounds=4)
        state_mod.append_round(self.run_dir, state, round_num=1, farm_dirs=[str(farm_dir)], job_ids=["1"], n_cases=1)
        state_mod.finalize(self.run_dir, state, final_status="DONE")

        qa_path = self.run_dir / "consolidated" / "qa_report.csv"
        write_qa_report(self.run_dir, {}, {}, state, qa_path)

        with open(qa_path) as f:
            rows = {(r["Ligand ID"], r["Target ID"]): r for r in csv.DictReader(f)}
        row = rows[("DB00001", "P00001")]
        self.assertEqual(row["status"], "FAILED_PREDICTION")
        self.assertEqual(row["reason"], "no_output_or_parse_error")

    def test_ledger_written_by_the_old_pipeline_is_migrated_not_blanked(self):
        """save() writes only canonical headings, so a registry carrying the
        DrugBank-era ones must be folded on load -- otherwise both id columns
        come back empty the first time an older ledger is written out."""
        from ln3d_pipeline.run_ledger import RunLedger

        path = self.work / "legacy_ledger.csv"
        path.write_text(
            "pair_key,DrugBank ID,UniProt ID,status,reason,round,cif_path,run_id\n"
            "DB1_P1,DB1,P1,SUCCESS,,,/tmp/x.cif,oldrun\n"
        )

        RunLedger(path).save()

        with open(path) as f:
            row = next(csv.DictReader(f))
        self.assertEqual(row["Ligand ID"], "DB1")
        self.assertEqual(row["Target ID"], "P1")
        self.assertTrue(RunLedger(path).is_settled("DB1", "P1"))

class LigandTypeStageDMatrixTest(unittest.TestCase):
    """Every ligand type, carried all the way to qa_report.csv.

    This class exists because of a specific escape. Phase 5 taught the
    pipeline to model five ligand classes and fixed consolidate_one so a case
    that never produces affinity still consolidates -- but Stage D kept a
    second, independent affinity assumption, and every successful
    protein/antibody/DNA/RNA case was reported as UNRESOLVED and never
    uploaded.

    It survived 76 tests because the suite had the same shape as the mistake:
    the multi-entity tests all stop at Stage A, and every Stage D test used a
    small-molecule fixture that *has* an affinity value, so the gate never
    fired. Each half was covered; the crossing was not.

    So the unit of testing here is deliberately the crossing itself -- ligand
    type x pipeline stage -- and the empty cells are visible rather than
    implicit.
    """

    LIGANDS = [
        ("SM1", "small_molecule", "CC(=O)Oc1ccccc1C(=O)O", ""),
        ("PROT1", "protein", "", "GIVEQCCTSICSLYQLENYCN"),
        ("AB1", "antibody", "", "QVQLVESGGGLVQPGGSLRLSCAAS"),
        ("DNA1", "dna", "", "ATGCATGCATGC"),
        ("RNA1", "rna", "", "AUGCAUGCAUGC"),
    ]
    TARGET_SEQUENCE = "MKVLWAALLVTFLAGCAKAKAVLVPVLYLLVCAAGL"

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self._saved = (cs.STATE_DIR, cs.RUN_LEDGER_PATH, cs.MAX_PROTEIN_LENGTH,
                       cs.GENERATE_CONFORMERS)
        cs.STATE_DIR = self.work / "state"
        cs.RUN_LEDGER_PATH = cs.STATE_DIR / "run_ledger.csv"
        cs.MAX_PROTEIN_LENGTH = 500
        cs.GENERATE_CONFORMERS = False  # irrelevant here, and slow

        self.run_dir = self.work / "matrix-run"
        self.input_csv = self.work / "matrix.csv"
        with open(self.input_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Ligand ID", "Ligand Type", "Ligand SMILES",
                             "Ligand Sequence", "Target ID", "Target Sequence"])
            for i, (lid, ltype, smiles, sequence) in enumerate(self.LIGANDS, start=1):
                writer.writerow([lid, ltype, smiles, sequence,
                                 f"P{i:05d}", self.TARGET_SEQUENCE])

    def tearDown(self):
        (cs.STATE_DIR, cs.RUN_LEDGER_PATH, cs.MAX_PROTEIN_LENGTH,
         cs.GENERATE_CONFORMERS) = self._saved
        self._tmp.cleanup()

    def _run_stage_a_then_fake_the_farm(self):
        """Stage A for real, then a farm whose results look exactly like a
        successful run: a CIF for every case, and an affinity value only for
        the small molecule, because that is the only one Boltz gives one."""
        from ln3d_pipeline.generate_yamls import run as stage_a_run
        from ln3d_pipeline.schema import parse_case_stem

        stage_a_run(self.run_dir, self.input_csv, generate_conformers=False)

        fake_cif = self.work / "fake.cif"
        fake_cif.write_text("data_fake\n")

        farm_dir = self.run_dir / "round_1" / "boltz2_farm"
        (farm_dir / "RESULTS").mkdir(parents=True)

        types = {lid: ltype for lid, ltype, _, _ in self.LIGANDS}
        stems = sorted(p.stem for p in (self.run_dir / "yamls").rglob("*.yaml"))
        self.assertEqual(len(stems), len(self.LIGANDS),
                         "Stage A should generate one case per ligand type")

        with open(farm_dir / "RESULTS" / "results.1_1.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["case", "cif_path", "affinity_pred_value"])
            for stem in stems:
                case_id = parse_case_stem(stem)
                self.assertIsNotNone(case_id, f"unparseable stem {stem}")
                ligand_id = case_id.pair[0]
                affinity = "1.23" if types[ligand_id] == "small_molecule" else ""
                writer.writerow([stem, str(fake_cif), affinity])
        return farm_dir

    def test_every_ligand_type_reaches_success_in_the_qa_report(self):
        from ln3d_pipeline import orchestration_state as state_mod
        from ln3d_pipeline.consolidate_and_qa import (
            copy_cifs, merge_across_farms, results_by_pair, write_qa_report,
        )

        farm_dir = self._run_stage_a_then_fake_the_farm()
        state = state_mod.init(self.run_dir, run_id="matrix-run", max_rounds=4)
        state_mod.append_round(self.run_dir, state, round_num=1,
                               farm_dirs=[str(farm_dir)], job_ids=["1"],
                               n_cases=len(self.LIGANDS))
        state_mod.finalize(self.run_dir, state, final_status="DONE")

        by_pair = results_by_pair(merge_across_farms(self.run_dir))
        cif_paths = copy_cifs(by_pair, self.run_dir / "consolidated")
        qa_path = self.run_dir / "consolidated" / "qa_report.csv"
        write_qa_report(self.run_dir, by_pair, cif_paths, state, qa_path)

        with open(qa_path) as f:
            statuses = {r["Ligand ID"]: r["status"] for r in csv.DictReader(f)}

        for ligand_id, ligand_type, _, _ in self.LIGANDS:
            with self.subTest(ligand_type=ligand_type):
                self.assertEqual(
                    statuses.get(ligand_id), "SUCCESS",
                    f"a {ligand_type} case with a structure on disk must be "
                    f"SUCCESS; affinity is not something Boltz produces for it",
                )

    def test_a_structure_is_copied_for_every_ligand_type(self):
        """The companion half: UNRESOLVED would also have meant Stage E never
        uploaded these, so confirm the CIF really is collected."""
        from ln3d_pipeline.consolidate_and_qa import (
            copy_cifs, merge_across_farms, results_by_pair,
        )

        self._run_stage_a_then_fake_the_farm()
        by_pair = results_by_pair(merge_across_farms(self.run_dir))
        cif_paths = copy_cifs(by_pair, self.run_dir / "consolidated")

        collected = {ligand_id for ligand_id, _ in cif_paths}
        self.assertEqual(collected, {lid for lid, _, _, _ in self.LIGANDS})


    def test_dry_run_uploader_is_idempotent_via_registry(self):
        from ln3d_pipeline.run_ledger import UploadRegistry
        from ln3d_pipeline.uploader.dry_run import DryRunUploader

        uploader = DryRunUploader(self.work / "would_upload.csv")
        self.assertTrue(uploader.healthcheck())
        result = uploader.upload(self.work / "fake.cif", {"Ligand ID": "DB1", "Target ID": "P1"})
        self.assertTrue(result.success)

        registry = UploadRegistry(self.work / "uploaded_registry.csv")
        self.assertFalse(registry.is_uploaded("DB1", "P1"))
        registry.set("DB1", "P1", remote_id=result.remote_id, uploaded_at="now", status="SUCCESS", run_id="test")
        registry.save()

        reloaded = UploadRegistry(self.work / "uploaded_registry.csv")
        self.assertTrue(reloaded.is_uploaded("DB1", "P1"))


class BackendGroupingTest(unittest.TestCase):
    """A subdirectory must never mix backends.

    Grouping used to key on Target ID alone, so an antibody and a small
    molecule sharing a target landed in one chunk -- which becomes
    unsubmittable the moment they route to different tools.
    """

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self._saved = (cs.STATE_DIR, cs.RUN_LEDGER_PATH, cs.MAX_PROTEIN_LENGTH,
                       cs.GENERATE_CONFORMERS)
        cs.STATE_DIR = self.work / "state"
        cs.RUN_LEDGER_PATH = cs.STATE_DIR / "run_ledger.csv"
        cs.MAX_PROTEIN_LENGTH = 500
        cs.GENERATE_CONFORMERS = False

        # Deliberately the hard case: one target, two ligand types that route
        # to different backends.
        self.input_csv = self.work / "shared_target.csv"
        with open(self.input_csv, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Ligand ID", "Ligand Type", "Ligand SMILES",
                             "Ligand Sequence", "Target ID", "Target Sequence",
                             "Epitope Residues"])
            target = "MKVLWAALLVTFLAGCAKAKAVLVPVLYLLVCAAGL"
            writer.writerow(["SM1", "small_molecule", "CC(=O)Oc1ccccc1C(=O)O", "",
                             "P00001", target, ""])
            # A *paired* antibody **with a known epitope**. Both halves are
            # needed to reach HADDOCK3: paired, so it is not single-domain,
            # and an epitope, so docking is the better method. Drop either
            # and it routes to Boltz-2 -- which is correct, and would stop
            # this test exercising what it is for.
            writer.writerow(["AB1", "antibody", "",
                             "QVQLVESGGGLVQPGGSLRLSCAAS|DIQMTQSPSSLSASVGDRVTITC",
                             "P00001", target, "12-18,24"])
            # And one nanobody, which must land with Boltz-2 rather than
            # with the antibody it superficially resembles.
            writer.writerow(["NB1", "antibody", "", "QVQLVESGGGLVQAGGSLRLSCAAS",
                             "P00001", target, ""])

    def tearDown(self):
        (cs.STATE_DIR, cs.RUN_LEDGER_PATH, cs.MAX_PROTEIN_LENGTH,
         cs.GENERATE_CONFORMERS) = self._saved
        self._tmp.cleanup()

    def test_the_same_antibody_without_an_epitope_goes_to_boltz(self):
        """The routing change, exercised through Stage A rather than the table.

        Same paired antibody as the fixture, epitope column blanked. It must
        collapse onto Boltz-2 and share one backend with everything else,
        because HADDOCK3 with no epitope is the "All Surface" scenario at
        0.075 top-1 against roughly 0.38 for co-folding.

        This is the cell a unit test on the routing table cannot reach: the
        bug it guards against is Stage A never reading the column, which
        would route every antibody to Boltz-2 and look correct here while
        being wrong for every row that *does* carry an epitope.
        """
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        blanked = self.work / "no_epitope.csv"
        with open(self.input_csv) as src, open(blanked, "w", newline="") as dst:
            rows = list(csv.DictReader(src))
            writer = csv.DictWriter(dst, fieldnames=rows[0].keys())
            writer.writeheader()
            for row in rows:
                row["Epitope Residues"] = ""
                writer.writerow(row)

        run_dir = self.work / "run_no_epitope"
        stage_a_run(run_dir, blanked, generate_conformers=False)

        with open(run_dir / "subdirectory_key.csv") as handle:
            backends = {r["backend"] for r in csv.DictReader(handle)}
        self.assertEqual(backends, {"boltz"})

    def test_one_target_two_backends_gives_two_subdirectories(self):
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        run_dir = self.work / "run"
        stage_a_run(run_dir, self.input_csv, generate_conformers=False)

        with open(run_dir / "subdirectory_key.csv") as handle:
            rows = list(csv.DictReader(handle))

        self.assertIn("backend", rows[0], "subdirectory_key must record the backend")
        self.assertEqual(len(rows), 2, "the shared target must split by backend")
        self.assertEqual(
            sorted(r["backend"] for r in rows), ["boltz", "haddock3"]
        )
        self.assertEqual({r["target_id"] for r in rows}, {"P00001"},
                         "both halves still belong to the same target")

    def test_a_nanobody_is_grouped_with_boltz_not_with_the_antibody(self):
        """The split is by chain count, so a single-domain antibody travels
        with the small molecule rather than with the paired antibody it looks
        like. Asserted on the real grouping rather than on route_for, because
        the subdirectory is what actually gets submitted to one backend."""
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        run_dir = self.work / "run-nanobody"
        stage_a_run(run_dir, self.input_csv, generate_conformers=False)

        backends = {}
        for subdir in sorted((run_dir / "yamls").iterdir()):
            for yaml_file in subdir.glob("*.yaml"):
                backends.setdefault(subdir.name, set()).add(yaml_file.stem)

        with open(run_dir / "subdirectory_key.csv") as handle:
            by_subdir = {r["subdir_code"]: r["backend"]
                         for r in csv.DictReader(handle)}

        placed = {}
        for subdir, stems in backends.items():
            for stem in stems:
                placed[stem.split("_")[1]] = by_subdir.get(subdir, "")

        self.assertEqual(placed.get("NB1"), "boltz", "a nanobody goes to Boltz-2")
        self.assertEqual(placed.get("AB1"), "haddock3", "a paired antibody does not")
        self.assertEqual(placed.get("SM1"), "boltz")

    def test_an_unroutable_ligand_type_fails_loudly_before_any_yaml(self):
        """Better a clear error in Stage A than a confusing one inside a farm."""
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        bad = self.work / "bad.csv"
        with open(bad, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Ligand ID", "Ligand Type", "Ligand Sequence",
                             "Target ID", "Target Sequence"])
            writer.writerow(["X1", "peptoid", "MKVLW", "P00001", "MKVLWAALLVTFLAGCAKA"])

        with self.assertRaises(Exception) as caught:
            stage_a_run(self.work / "run-bad", bad, generate_conformers=False)
        self.assertIn("peptoid", str(caught.exception).lower())


class ApoCaseIdentityTest(unittest.TestCase):
    """`<n>__<target>`: a case with no ligand.

    The empty slot is kept rather than collapsing to two fields, and the
    reason is a real ambiguity rather than taste. `_P` marks the first case
    in every chunk, so it is common; a two-field `0_P00001_P` reads equally
    well as (file 0, ligand P00001, pilot) and (file 0, target P00001,
    pilot). With three fields it cannot be ambiguous, because an underscore
    is already forbidden inside an identifier.
    """

    def test_an_ordinary_stem_parses_exactly_as_before(self):
        """The regression this shape exists to prevent."""
        from ln3d_pipeline.schema import parse_case_stem

        case = parse_case_stem("0_DB00001_P00001_P")
        self.assertEqual(case.ligand_id, "DB00001")
        self.assertEqual(case.target_id, "P00001")
        self.assertTrue(case.is_pilot)
        self.assertFalse(case.is_apo)

    def test_an_apo_pilot_stem_parses_as_apo_not_as_a_ligand_called_P(self):
        from ln3d_pipeline.schema import parse_case_stem

        case = parse_case_stem("0__P00001_P")
        self.assertIsNone(case.ligand_id)
        self.assertEqual(case.target_id, "P00001")
        self.assertTrue(case.is_pilot)
        self.assertTrue(case.is_apo)

    def test_the_ledger_key_stays_a_two_tuple(self):
        """Everything downstream joins on `.pair`. If an apo case changed
        its shape, the ledger and every consumer would need migrating."""
        from ln3d_pipeline.schema import parse_case_stem

        self.assertEqual(parse_case_stem("0__P00001").pair, ("", "P00001"))
        self.assertEqual(parse_case_stem("0_DB1_P1").pair, ("DB1", "P1"))

    def test_none_is_distinguishable_from_an_empty_ligand_id(self):
        """`ligand_id is None` means "no ligand"; `.pair` flattens it to ""
        only for the join key. Code that cares can tell them apart without
        comparing strings."""
        from ln3d_pipeline.schema import parse_case_stem

        apo = parse_case_stem("0__P00001")
        self.assertIsNone(apo.ligand_id)
        self.assertEqual(apo.pair[0], "")

    def test_a_structure_key_works_as_a_target_id(self):
        """Prefold cases are named by their sequence key, which is hex."""
        from ln3d_pipeline.schema import parse_case_stem

        case = parse_case_stem("12__a1b2c3d4e5f6a7b8")
        self.assertTrue(case.is_apo)
        self.assertEqual(case.target_id, "a1b2c3d4e5f6a7b8")


class ApoFoldThroughStageATest(unittest.TestCase):
    """A row with no ligand folds its target alone.

    The single most basic thing Boltz-2 does, and the pipeline could not
    express it: build_complex refused a case with no ligand, and every row
    had to carry a ligand representation.
    """

    TARGET = "MKVLWAALLVTFLAGCAKAKAVLVPVLYLLVCAAGL"

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self._saved = (cs.STATE_DIR, cs.RUN_LEDGER_PATH, cs.GENERATE_CONFORMERS)
        cs.STATE_DIR = self.work / "state"
        cs.RUN_LEDGER_PATH = cs.STATE_DIR / "run_ledger.csv"
        cs.GENERATE_CONFORMERS = False

    def tearDown(self):
        (cs.STATE_DIR, cs.RUN_LEDGER_PATH, cs.GENERATE_CONFORMERS) = self._saved
        self._tmp.cleanup()

    def _input(self, rows, header):
        path = self.work / "input.csv"
        with open(path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
        return path

    def test_a_row_with_no_ligand_produces_a_case(self):
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        source = self._input(
            [["", "", "", "P00001", self.TARGET]],
            ["Ligand ID", "Ligand Type", "Ligand SMILES", "Target ID",
             "Target Sequence"],
        )
        run_dir = self.work / "run"
        stage_a_run(run_dir, source, generate_conformers=False)

        written = sorted((run_dir / "yamls").rglob("*.yaml"))
        self.assertEqual(len(written), 1, "the apo row must produce one case")

    def test_the_case_is_named_with_an_empty_ligand_slot(self):
        from ln3d_pipeline.generate_yamls import run as stage_a_run
        from ln3d_pipeline.schema import parse_case_stem

        source = self._input(
            [["", "", "", "P00001", self.TARGET]],
            ["Ligand ID", "Ligand Type", "Ligand SMILES", "Target ID",
             "Target Sequence"],
        )
        run_dir = self.work / "run"
        stage_a_run(run_dir, source, generate_conformers=False)

        stem = next((run_dir / "yamls").rglob("*.yaml")).stem
        case = parse_case_stem(stem)
        self.assertIsNotNone(case, f"{stem!r} must parse back")
        self.assertTrue(case.is_apo)
        self.assertEqual(case.target_id, "P00001")

    def test_the_case_carries_the_target_and_no_affinity(self):
        import yaml
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        source = self._input(
            [["", "", "", "P00001", self.TARGET]],
            ["Ligand ID", "Ligand Type", "Ligand SMILES", "Target ID",
             "Target Sequence"],
        )
        run_dir = self.work / "run"
        stage_a_run(run_dir, source, generate_conformers=False)

        case = yaml.safe_load(next((run_dir / "yamls").rglob("*.yaml")).read_text())
        self.assertEqual(len(case["sequences"]), 1)
        self.assertNotIn("properties", case, "no binder, so no affinity block")

    def test_a_named_but_undescribed_ligand_is_still_an_error(self):
        """The distinction that keeps this safe. A row naming a ligand it
        does not describe is a mistake -- somebody meant to supply one and
        it went missing -- while a row naming none is a fold request."""
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        # A valid companion row, so the run completes and the assertion is
        # about the bad row rather than about an input where everything was
        # dropped -- which Stage A refuses outright, for good reason.
        source = self._input(
            [["DB00001", "", "", "P00001", self.TARGET],
             ["DB2", "small_molecule", "CC(=O)Oc1ccccc1C(=O)O", "P00002", self.TARGET]],
            ["Ligand ID", "Ligand Type", "Ligand SMILES", "Target ID",
             "Target Sequence"],
        )
        run_dir = self.work / "run"
        stage_a_run(run_dir, source, generate_conformers=False)

        stems = [p.stem for p in (run_dir / "yamls").rglob("*.yaml")]
        self.assertEqual(len(stems), 1, "only the valid row may produce a case")
        self.assertIn("DB2", stems[0],
                      "a named-but-undescribed ligand must not silently "
                      "become an apo fold")

    def test_an_ordinary_row_still_needs_its_ligand(self):
        """Relaxing the rule must not relax it for rows that do have a
        ligand type declared."""
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        source = self._input(
            [["DB1", "small_molecule", "", "P00001", self.TARGET],
             ["DB2", "small_molecule", "CC(=O)Oc1ccccc1C(=O)O", "P00002", self.TARGET]],
            ["Ligand ID", "Ligand Type", "Ligand SMILES", "Target ID",
             "Target Sequence"],
        )
        run_dir = self.work / "run"
        stage_a_run(run_dir, source, generate_conformers=False)

        stems = [p.stem for p in (run_dir / "yamls").rglob("*.yaml")]
        self.assertEqual(len(stems), 1)
        self.assertIn("DB2", stems[0],
                      "a declared small molecule with no SMILES is still an "
                      "error, not an apo fold")

    def test_an_apo_row_and_a_normal_row_can_share_an_input(self):
        from ln3d_pipeline.generate_yamls import run as stage_a_run
        from ln3d_pipeline.schema import parse_case_stem

        source = self._input(
            [["", "", "", "P00001", self.TARGET],
             ["DB1", "small_molecule", "CC(=O)Oc1ccccc1C(=O)O", "P00002", self.TARGET]],
            ["Ligand ID", "Ligand Type", "Ligand SMILES", "Target ID",
             "Target Sequence"],
        )
        run_dir = self.work / "run"
        stage_a_run(run_dir, source, generate_conformers=False)

        cases = [parse_case_stem(p.stem) for p in (run_dir / "yamls").rglob("*.yaml")]
        self.assertEqual(len(cases), 2)
        self.assertEqual(sorted(c.is_apo for c in cases), [False, True])


if __name__ == "__main__":
    unittest.main()
