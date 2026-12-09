"""
Aggregation wired into the pipeline: a case's structure goes into a
container and its loose copy stops existing.

The storage layer has its own tests (tests/test_aggregate.py). What is
tested here is the part that can lose data: the ordering around the
deletion, and whether every consumer that used to open a path can still
reach a structure that no longer has one.

    python -m unittest tests.test_aggregated_consolidation -v
"""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline import aggregate as A
from ln3d_pipeline.framework.cleanup_batch_cache import sweep_batch
from ln3d_pipeline.framework.cleanup_source_yamls import (
    sweep_source_yamls,
    verify_case_complete_for_deletion,
)
from ln3d_pipeline.framework.consolidate_case_result import consolidate_one

CIF = "data_fake\n_entry.id FAKE\nATOM 1 N . ALA A 1 1 0.0 0.0 0.0\n"


class CaseOnDisk(unittest.TestCase):
    """A finished Boltz case, as the farm would leave it."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.out_dir = self.work / "out"
        self.results = self.work / "RESULTS" / "results.1.csv"
        self.container = self.work / "RESULTS" / "structures.1.sqlite"

    def tearDown(self):
        self._tmp.cleanup()

    def make_case(self, stem, *, subdir="000", affinity=True):
        batch = self.out_dir / f"boltz_results_{subdir}"
        pred = batch / "predictions" / stem
        pred.mkdir(parents=True, exist_ok=True)
        (pred / f"{stem}_model_0.cif").write_text(CIF)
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
            (pred / f"affinity_{stem}.json").write_text(json.dumps(
                {"affinity_pred_value": 1.5, "affinity_probability_binary": 0.7}
            ))
        return pred

    def rows(self):
        with open(self.results, newline="") as f:
            return list(csv.DictReader(f))


class WriteThenDeleteTest(CaseOnDisk):
    def test_the_structure_moves_into_the_container_and_the_directory_goes(self):
        """Both inodes, not one. Keeping the directory would halve the saving
        for no benefit -- everything else in it was already deleted."""
        stem = "0_DB00001_P00734_P"
        pred = self.make_case(stem)

        code = consolidate_one(self.out_dir, "000", stem, self.results,
                               structures=self.container, output_format=A.SQLITE)

        self.assertEqual(code, 0)
        self.assertFalse(pred.exists(), "predictions/<stem>/ survived")
        with A.open_aggregator(A.SQLITE, self.container) as store:
            self.assertEqual(store.read(("DB00001", "P00734")).decode(), CIF)

    def test_the_row_points_into_the_container(self):
        """A row naming a path that no longer exists would make every
        structure unreachable while reporting the run a success."""
        stem = "0_DB00001_P00734_P"
        self.make_case(stem)
        consolidate_one(self.out_dir, "000", stem, self.results,
                        structures=self.container, output_format=A.SQLITE)

        row = self.rows()[0]
        container, pair = A.parse_locator(row["cif_path"])
        self.assertEqual(Path(container), self.container)
        self.assertEqual(pair, ("DB00001", "P00734"))
        self.assertEqual(row["structure_format"], "cif")
        self.assertEqual(row["subdir"], "000")

    def test_an_apo_case_round_trips(self):
        """Phase 19 cases have no ligand, so they key on an empty string --
        which a container has to accept and a locator has to survive."""
        stem = "0__P00734_P"
        self.make_case(stem, affinity=False)
        consolidate_one(self.out_dir, "000", stem, self.results,
                        structures=self.container, output_format=A.SQLITE)

        _, pair = A.parse_locator(self.rows()[0]["cif_path"])
        self.assertEqual(pair, ("", "P00734"))
        with A.open_aggregator(A.SQLITE, self.container) as store:
            self.assertEqual(store.read(("", "P00734")).decode(), CIF)

    def test_without_a_container_nothing_changes(self):
        """The `files` default is what every existing run and test means by
        consolidation, so opting out has to be exactly the old behaviour."""
        stem = "0_DB00001_P00734_P"
        pred = self.make_case(stem)

        self.assertEqual(consolidate_one(self.out_dir, "000", stem, self.results), 0)
        self.assertTrue((pred / f"{stem}_model_0.cif").is_file())
        self.assertEqual(self.rows()[0]["cif_path"],
                         str(pred / f"{stem}_model_0.cif"))

    def test_a_structure_that_cannot_be_stored_deletes_nothing(self):
        """The failure that matters. If storing fails and we delete anyway,
        the case is gone -- so an unstorable structure must read as "not
        ready", which is the one status that destroys nothing."""
        stem = "not-a-valid-case-stem"
        pred = self.make_case(stem)

        code = consolidate_one(self.out_dir, "000", stem, self.results,
                               structures=self.container, output_format=A.SQLITE)

        self.assertEqual(code, 1)
        self.assertTrue((pred / f"{stem}_model_0.cif").is_file())
        self.assertFalse(self.results.exists(), "a row was written for a case we could not store")


class VerificationThroughTheContainerTest(CaseOnDisk):
    """cleanup_source_yamls deletes the one input that could regenerate a
    case, so its re-check has to keep working when there is no file."""

    def test_a_locator_verifies_like_a_path(self):
        stem = "0_DB00001_P00734_P"
        self.make_case(stem)
        consolidate_one(self.out_dir, "000", stem, self.results,
                        structures=self.container, output_format=A.SQLITE)
        row = self.rows()[0]

        ok, reason = verify_case_complete_for_deletion(row["cif_path"], row)
        self.assertTrue(ok, reason)

    def test_a_missing_entry_refuses(self):
        """Refusing to delete is the safe error here, so a container that
        does not hold the pair must not read as "fine"."""
        with A.open_aggregator(A.SQLITE, self.container):
            pass
        locator = A.locator(A.SQLITE, self.container, ("DB00001", "P00734"))
        ok, reason = verify_case_complete_for_deletion(
            locator, {"affinity_pred_value": 1.5, "affinity_probability_binary": 0.7}
        )
        self.assertFalse(ok)
        self.assertIn("container", reason)

    def test_a_truncated_blob_refuses(self):
        """The sha256 the container stores exists for exactly this: a short
        blob is still syntactically a structure."""
        import sqlite3
        import zlib

        stem = "0_DB00001_P00734_P"
        self.make_case(stem)
        consolidate_one(self.out_dir, "000", stem, self.results,
                        structures=self.container, output_format=A.SQLITE)
        db = sqlite3.connect(str(self.container))
        db.execute("UPDATE structures SET content = ?", (zlib.compress(b"data_short\n"),))
        db.commit()
        db.close()

        row = self.rows()[0]
        ok, reason = verify_case_complete_for_deletion(row["cif_path"], row)
        self.assertFalse(ok)

    def test_a_source_yaml_is_still_cleaned_up(self):
        """The end the verification serves. A locator carries no batch path,
        so without the `subdir` column an aggregated run would keep every
        source YAML it ever wrote -- 400,000 inodes of them."""
        stem = "0_DB00001_P00734_P"
        self.make_case(stem, subdir="007")
        consolidate_one(self.out_dir, "007", stem, self.results,
                        structures=self.container, output_format=A.SQLITE)

        yaml_root = self.work / "yamls"
        (yaml_root / "007").mkdir(parents=True)
        source = yaml_root / "007" / f"{stem}.yaml"
        source.write_text("sequences:\n  - protein:\n      id: A\nproperties:\n  - affinity:\n      binder: B\n")

        stats = sweep_source_yamls(self.results.parent, yaml_root, dry_run=False)
        self.assertEqual(stats["deleted"], 1, stats)
        self.assertFalse(source.exists())


class LeftoverSweepTest(CaseOnDisk):
    def test_an_already_consolidated_directory_is_reclaimed_when_aggregating(self):
        """A consolidation interrupted between deleting the structure and
        deleting its record leaves a directory nothing will ever revisit:
        the sweep skips it as already done. Rare, but it never goes away,
        and rare times 400,000 is not rare."""
        stem = "0_DB00001_P00734_P"
        pred = self.make_case(stem)
        self.results.parent.mkdir(parents=True, exist_ok=True)
        self.results.write_text(f"case,cif_path\n{stem},x\n")

        stats = sweep_batch(self.out_dir, "000", self.results.parent, self.results,
                            structures=self.container, output_format=A.SQLITE)

        self.assertEqual(stats["leftovers_removed"], 1)
        self.assertFalse(pred.exists())

    def test_the_same_directory_is_left_alone_without_aggregation(self):
        """Without a container that directory holds the .cif the run is
        deliberately keeping. Deleting it would be the data loss this whole
        phase is trying to avoid."""
        stem = "0_DB00001_P00734_P"
        pred = self.make_case(stem)
        self.results.parent.mkdir(parents=True, exist_ok=True)
        self.results.write_text(f"case,cif_path\n{stem},x\n")

        stats = sweep_batch(self.out_dir, "000", self.results.parent, self.results)

        self.assertEqual(stats["leftovers_removed"], 0)
        self.assertTrue((pred / f"{stem}_model_0.cif").is_file())


class MixedVintageResultsTest(unittest.TestCase):
    """A run resumed after an upgrade has metajobs of both vintages."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.farm = Path(self._tmp.name) / "farm"
        (self.farm / "RESULTS").mkdir(parents=True)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_column_only_newer_metajobs_write_survives(self):
        """combine_results used to take its header from whichever file came
        first. If that was an older metajob's, `subdir` disappeared from
        every row -- and without it an aggregated run can never clean up a
        source YAML, because a container locator holds no batch path."""
        from ln3d_pipeline.framework.combine_results import combine_results

        (self.farm / "RESULTS" / "results.1.csv").write_text(
            "case,cif_path\nold_case,/some/path.cif\n"
        )
        (self.farm / "RESULTS" / "results.2.csv").write_text(
            "case,cif_path,structure_format,subdir\n"
            "new_case,store.sqlite::DB1/P1,cif,000\n"
        )

        out = self.farm / "RESULTS" / "combined_results.csv"
        combine_results(self.farm, out)

        with open(out, newline="") as f:
            rows = {r["case"]: r for r in csv.DictReader(f)}
        self.assertEqual(rows["new_case"]["subdir"], "000")
        self.assertEqual(rows["old_case"]["subdir"], "",
                         "an older row should be blank, not missing")


class StageDMergeTest(unittest.TestCase):
    """Many writers during the run, one artefact after it -- the same step
    combine_results performs for the per-metajob CSVs."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.run_dir = Path(self._tmp.name) / "run"
        self.consolidated = self.run_dir / "consolidated"
        self.source = Path(self._tmp.name) / "model.cif"
        self.source.write_text(CIF)

    def tearDown(self):
        self._tmp.cleanup()

    def _metajob(self, farm, job_id, pairs):
        results = self.run_dir / "round_1" / farm / "RESULTS"
        results.mkdir(parents=True, exist_ok=True)
        with A.open_aggregator(A.SQLITE, results / f"structures.{job_id}.sqlite") as store:
            for pair in pairs:
                store.write(pair, self.source)

    def test_every_metajobs_container_ends_up_in_one(self):
        from ln3d_pipeline.consolidate_and_qa import merge_structures

        self._metajob("boltz2_farm", "100_1", [("DB1", "P1"), ("DB2", "P2")])
        self._metajob("boltz2_farm", "100_2", [("DB3", "P3")])
        by_pair = {("DB1", "P1"): {}, ("DB2", "P2"): {}, ("DB3", "P3"): {}}

        located = merge_structures(self.run_dir, by_pair, self.consolidated)

        self.assertEqual(set(located), set(by_pair))
        kind, container = A.find_container(self.run_dir)
        self.assertEqual(kind, A.SQLITE)
        with A.open_aggregator(kind, container) as store:
            self.assertEqual(len(list(store.pairs())), 3)

    def test_a_pair_with_a_row_but_no_structure_is_not_located(self):
        """A metajob killed between committing the structure and writing its
        row -- and the reverse -- are both real. Only the intersection is a
        structure anything can open, so only that gets a locator."""
        from ln3d_pipeline.consolidate_and_qa import merge_structures

        self._metajob("boltz2_farm", "100_1", [("DB1", "P1")])
        by_pair = {("DB1", "P1"): {}, ("DB9", "P9"): {}}

        located = merge_structures(self.run_dir, by_pair, self.consolidated)
        self.assertEqual(set(located), {("DB1", "P1")})

    def test_a_run_without_containers_falls_through(self):
        """Stage D decides from the artefacts, not from a config that may
        have been edited since the run was submitted."""
        from ln3d_pipeline.consolidate_and_qa import merge_structures

        (self.run_dir / "round_1" / "boltz2_farm" / "RESULTS").mkdir(parents=True)
        self.assertEqual(merge_structures(self.run_dir, {("DB1", "P1"): {}},
                                          self.consolidated), {})


class PendingBatchIsNotSweptTest(CaseOnDisk):
    """The pre-batch sweep must not touch cases the batch is about to run.

    Found on a real farm 2026-12-09, run buga-test-20261209-132817: a retry
    round's sweep "rescued" 36 cases and boltz then died on
    `pre_affinity_05_TEST005_P69905.npz`. The sweep had deleted it seconds
    earlier, while the case sat in the very batch about to run.

    Reachable because `out_dir` is shared across rounds while `--results-dir`
    is only the current farm's, so a fresh retry round starts with an empty
    already-consolidated set and judges the previous round's leftovers --
    including its own retry set -- as needing rescue.
    """

    def _ready_case(self, stem):
        """A case boltz finished and nothing has consolidated yet."""
        pred = self.make_case(stem)
        self.assertTrue((pred / f"pre_affinity_{stem}.npz").is_file())
        return pred

    def test_a_case_in_the_pending_batch_keeps_its_pre_affinity_npz(self):
        """The npz is the whole point. Boltz skips the structure because
        predictions/<stem>/ exists, then runs affinity and opens this file
        outside any handler -- so deleting it kills the batch, not the case."""
        stem = "0_DB00001_P00734_P"
        pred = self._ready_case(stem)

        stats = sweep_batch(
            self.out_dir, "000", self.results.parent, self.results,
            skip_stems={stem},
        )

        self.assertEqual(stats["skipped_pending"], 1)
        self.assertEqual(stats["rescued"], 0)
        self.assertTrue((pred / f"pre_affinity_{stem}.npz").is_file(),
                        "the sweep deleted the npz boltz is about to read")
        self.assertFalse(self.results.exists(),
                         "the sweep consolidated a case the batch will run")

    def test_without_the_skip_it_would_consolidate_it(self):
        """Pins that the guard is what prevents this, not some accident of
        the fixture -- the same case with no skip set is swept, exactly as
        it was on the real farm."""
        stem = "0_DB00001_P00734_P"
        pred = self._ready_case(stem)

        stats = sweep_batch(self.out_dir, "000", self.results.parent, self.results)

        self.assertEqual(stats["rescued"], 1)
        self.assertFalse((pred / f"pre_affinity_{stem}.npz").is_file())

    def test_cases_outside_the_pending_batch_are_still_rescued(self):
        """The sweep still has a job to do: an orphan from an earlier
        crashed attempt that nothing is about to re-run."""
        pending, orphan = "0_DB00001_P00734_P", "1_DB00002_P00734"
        self._ready_case(pending)
        self._ready_case(orphan)

        stats = sweep_batch(
            self.out_dir, "000", self.results.parent, self.results,
            skip_stems={pending},
        )

        self.assertEqual(stats["skipped_pending"], 1)
        self.assertEqual(stats["rescued"], 1)
        self.assertEqual([r["case"] for r in self.rows()], [orphan])


class GeneratedRunnerTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _script(self, output_format):
        from ln3d_pipeline.framework.meta_farm_integration import MetaFarmIntegration

        path = self.work / f"single_case_{output_format}.sh"
        MetaFarmIntegration.create_batch_case_script(
            output_path=str(path), out_dir=str(self.work / "out"),
            output_format=output_format,
        )
        return path.read_text()

    def test_the_runner_names_a_container_per_metajob(self):
        """One per writer, like results.$METAJOB_ID.csv beside it. A shared
        one would mean lock contention or a corrupt archive."""
        script = self._script("sqlite")
        self.assertIn("--structures RESULTS/structures.$METAJOB_ID.sqlite", script)
        self.assertIn("--output-format sqlite", script)

    def test_the_default_runner_is_unchanged(self):
        """The golden farm tests pin this script byte for byte, and a run
        that did not ask for aggregation must not get it."""
        script = self._script("files")
        self.assertNotIn("--structures", script)
        self.assertNotIn("--output-format", script)

    def test_only_the_pre_batch_sweep_protects_the_pending_batch(self):
        """The guard belongs before boltz, not after. The final sweep runs
        once the batch is done, when deleting a pre_affinity npz is exactly
        the cleanup it exists to do -- carrying the skip there would leak a
        file per case for the whole run."""
        script = self._script("files")
        self.assertEqual(script.count("--skip-stems-in"), 1)
        before, after = script.split("boltz predict", 1)
        self.assertIn("--skip-stems-in", before)
        self.assertNotIn("--skip-stems-in", after)


if __name__ == "__main__":
    unittest.main()
