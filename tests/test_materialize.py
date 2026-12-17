"""
Rebuilding a batch's inputs at run time instead of writing them all up front.

Two things are being protected here. The first is equivalence: a rebuilt
YAML must be what Stage A would have written, or the run folds something
different from what was asked for. The second is the retry loop, which
learned what a failed batch still owes by *listing* its directory -- an
answer that is silently empty when there is no directory to list.

    python -m unittest tests.test_materialize -v
"""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline import materialize as M
from ln3d_pipeline.config import cluster_settings as cs


def _write(path, rows, header):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


class RunFixture(unittest.TestCase):
    """A run directory as Stage A leaves it, built by hand so the tests do
    not depend on RDKit or on filtering."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.run_dir = Path(self._tmp.name) / "run"
        self.run_dir.mkdir(parents=True)

        _write(
            self.run_dir / "input.csv",
            [
                ("DB1", "small_molecule", "CCO", "", "T1", "MKVLWAALLVTFLAGCAKA"),
                ("DB2", "small_molecule", "CCC", "", "T1", "MKVLWAALLVTFLAGCAKA"),
                ("DB3", "small_molecule", "CCN", "", "T2", "MKQLEDKVEELLSKNYHLE"),
            ],
            ["Ligand ID", "Ligand Type", "Ligand SMILES", "Ligand Sequence",
             "Target ID", "Target Sequence"],
        )
        _write(
            self.run_dir / "case_manifest.csv",
            [
                ("00", "0_DB1_T1_P", 0, 1),
                ("00", "1_DB2_T1", 1, 0),
                ("01", "2_DB3_T2_P", 2, 1),
            ],
            ["subdir_code", "case_stem", "row_index", "is_pilot"],
        )
        self.dest = Path(self._tmp.name) / "dest"

    def tearDown(self):
        self._tmp.cleanup()


class MaterializeTest(RunFixture):
    def test_a_batch_is_rebuilt_with_the_names_the_manifest_gave(self):
        out = M.materialize_subdir(self.run_dir, "00", self.dest)
        self.assertEqual(
            sorted(p.name for p in out.glob("*.yaml")),
            ["0_DB1_T1_P.yaml", "1_DB2_T1.yaml"],
        )
        self.assertEqual(out.name, "00",
                         "boltz names its output tree after this directory")

    def test_each_case_gets_its_own_rows_data(self):
        """row_index is the whole contract. If it resolved to the wrong row
        the YAML would still be well-formed and named correctly, and the run
        would fold the wrong molecule without complaint."""
        import yaml as pyyaml

        out = M.materialize_subdir(self.run_dir, "00", self.dest)
        built = {
            p.stem: pyyaml.safe_load(p.read_text())
            for p in out.glob("*.yaml")
        }
        smiles = {
            stem: [e["ligand"]["smiles"] for e in case["sequences"] if "ligand" in e]
            for stem, case in built.items()
        }
        self.assertEqual(smiles["0_DB1_T1_P"], ["CCO"])
        self.assertEqual(smiles["1_DB2_T1"], ["CCC"])

    def test_only_stems_restricts_the_rebuild(self):
        """What the retry round depends on. Rebuilding a case that already
        consolidated puts it back in boltz's manifest, whose affinity pass
        then opens the npz consolidation deleted and takes the whole batch
        down -- every round, until max_rounds."""
        out = M.materialize_subdir(self.run_dir, "00", self.dest,
                                   only_stems=["1_DB2_T1"])
        self.assertEqual([p.name for p in out.glob("*.yaml")], ["1_DB2_T1.yaml"])

    def test_an_unknown_batch_is_refused_rather_than_empty(self):
        """An empty batch would be reported by the runner as 'boltz produced
        no output', which blames the wrong stage and retries three times."""
        with self.assertRaises(M.MaterializeError):
            M.materialize_subdir(self.run_dir, "99", self.dest)

    def test_a_manifest_that_outruns_the_input_is_refused(self):
        _write(
            self.run_dir / "case_manifest.csv",
            [("00", "9_DBX_T9_P", 99, 1)],
            ["subdir_code", "case_stem", "row_index", "is_pilot"],
        )
        with self.assertRaises(M.MaterializeError) as caught:
            M.materialize_subdir(self.run_dir, "00", self.dest)
        self.assertIn("99", str(caught.exception))

    def test_case_stems_needs_no_files(self):
        self.assertEqual(sorted(M.case_stems(self.run_dir, "00")),
                         ["0_DB1_T1_P", "1_DB2_T1"])

    def test_a_populated_msa_cache_is_written_into_the_yaml(self):
        """Generating at run time means the cache already exists, so the
        real path goes in directly and patch_msa_references has nothing
        left to do."""
        import yaml as pyyaml
        from ln3d_pipeline.framework.msa_handler import msa_key

        cache = self.run_dir / "msa_cache"
        cache.mkdir()
        (cache / f"{msa_key('MKVLWAALLVTFLAGCAKA')}.csv").write_text("101,0\n-,SEQ\n")

        out = M.materialize_subdir(self.run_dir, "00", self.dest)
        case = pyyaml.safe_load((out / "0_DB1_T1_P.yaml").read_text())
        proteins = [e["protein"] for e in case["sequences"] if "protein" in e]
        self.assertTrue(proteins[0]["msa"].endswith(".csv"), proteins[0])


class RetryLoopTest(RunFixture):
    """The interaction that would have been silent.

    Stage C used to learn what a failed batch still owed by listing its
    directory. With inputs materialised per batch there is nothing to list,
    so every failed batch reports 'nothing outstanding' and the retry loop
    quietly stops retrying.
    """

    def test_pending_cases_come_from_the_manifest_when_nothing_is_on_disk(self):
        from ln3d_pipeline.orchestrate import pending_yamls

        subdir = self.run_dir / "yamls" / "00"      # deliberately never created
        pending = pending_yamls(str(subdir), set(), run_dir=self.run_dir)
        self.assertEqual(sorted(p.stem for p in pending),
                         ["0_DB1_T1_P", "1_DB2_T1"])

    def test_already_consolidated_cases_are_excluded(self):
        from ln3d_pipeline.orchestrate import pending_yamls

        subdir = self.run_dir / "yamls" / "00"
        pending = pending_yamls(str(subdir), {"0_DB1_T1_P"}, run_dir=self.run_dir)
        self.assertEqual([p.stem for p in pending], ["1_DB2_T1"])

    def test_without_a_run_dir_the_old_behaviour_is_unchanged(self):
        """A run whose YAMLs really are on disk must keep listing them, and
        an older run with no manifest must not start inventing cases."""
        from ln3d_pipeline.orchestrate import pending_yamls

        subdir = self.run_dir / "yamls" / "00"
        subdir.mkdir(parents=True)
        (subdir / "0_DB1_T1_P.yaml").write_text("sequences: []\n")
        self.assertEqual(
            [p.name for p in pending_yamls(str(subdir), set())],
            ["0_DB1_T1_P.yaml"],
        )
        self.assertEqual(pending_yamls(str(self.run_dir / "nope"), set()), [])

    def test_a_retry_round_rebuilds_only_the_outstanding_cases(self):
        """The Phase 2 fix, preserved. The retry directory must hold the
        pending case and *not* the finished one."""
        from ln3d_pipeline.orchestrate import materialize_retry_subdir, pending_yamls

        subdir = self.run_dir / "yamls" / "00"
        retry_root = self.run_dir / "round_2" / "retry_yamls"
        pending = pending_yamls(str(subdir), {"0_DB1_T1_P"}, run_dir=self.run_dir)

        dest = Path(materialize_retry_subdir(
            str(subdir), retry_root, pending, run_dir=self.run_dir
        ))

        self.assertEqual([p.name for p in dest.glob("*.yaml")], ["1_DB2_T1.yaml"])
        self.assertEqual(dest.name, "00",
                         "the basename is what consolidation looks results up by")


class QaReportTest(RunFixture):
    """The same silent listing, one stage later.

    The QA report finds which pairs were in an MSA-excluded or permanently
    failed batch by listing that batch's YAMLs. With inputs materialised per
    batch there are none, so those pairs came out UNRESOLVED instead of with
    the reason they failed.
    """

    def test_a_batch_with_no_yamls_is_read_from_the_manifest(self):
        from ln3d_pipeline.schema import pairs_in_subdir

        pairs = sorted(c.pair for c in pairs_in_subdir(self.run_dir / "yamls", "00"))
        self.assertEqual(pairs, [("DB1", "T1"), ("DB2", "T1")])

    def test_yamls_on_disk_still_win(self):
        """A retry directory holds only what is outstanding; the manifest
        would name the whole batch."""
        from ln3d_pipeline.schema import pairs_in_subdir

        subdir = self.run_dir / "yamls" / "00"
        subdir.mkdir(parents=True)
        (subdir / "1_DB2_T1.yaml").write_text("sequences: []\n")
        pairs = [c.pair for c in pairs_in_subdir(self.run_dir / "yamls", "00")]
        self.assertEqual(pairs, [("DB2", "T1")])

    def test_a_run_with_no_manifest_keeps_the_old_answer(self):
        from ln3d_pipeline.schema import pairs_in_subdir

        (self.run_dir / "case_manifest.csv").unlink()
        self.assertEqual(list(pairs_in_subdir(self.run_dir / "yamls", "00")), [])

    def test_msa_excluded_pairs_keep_their_reason(self):
        from ln3d_pipeline.consolidate_and_qa import _read_msa_excluded

        _write(self.run_dir / "msa_excluded_subdirs.csv",
               [("01", "T2")], ["subdir_code", "target_id"])
        entries = _read_msa_excluded(self.run_dir)
        self.assertEqual(list(entries), [("DB3", "T2")])
        self.assertEqual(entries[("DB3", "T2")]["status"], "FAILED_MSA_PRECOMPUTE")


class MsaContainerTest(RunFixture):
    """One <msa_key>.csv per distinct sequence is cheap for 2,790 targets
    and ruinous for 400,000 single-sequence folds, where the cache
    approaches one file per case."""

    def setUp(self):
        super().setUp()
        from ln3d_pipeline import aggregate, msa_store
        from ln3d_pipeline.framework.msa_handler import msa_key

        self.msa_store, self.msa_key = msa_store, msa_key
        self.kind = aggregate.SQLITE
        self.container = msa_store.container_path(self.run_dir, self.kind)
        self.sequences = ["MKVLWAALLVTFLAGCAKA", "MKQLEDKVEELLSKNYHLE"]

    def _pack_all(self):
        work = self.run_dir / "work"
        work.mkdir(exist_ok=True)
        for seq in self.sequences:
            key = self.msa_key(seq)
            loose = work / f"{key}.csv"
            loose.write_text(f"101,0\n-,{seq}\n")
            self.msa_store.pack(self.container, self.kind, key, loose)
        return work

    def test_packing_removes_the_loose_copy(self):
        """The saving is only real if the file goes. Write, read back, then
        delete -- the loose copy is the only one until the container has
        verifiably taken it."""
        work = self._pack_all()
        self.assertEqual(list(work.iterdir()), [])
        self.assertEqual(len(self.msa_store.have(self.container, self.kind)),
                         len(self.sequences))

    def test_an_msa_round_trips(self):
        self._pack_all()
        key = self.msa_key(self.sequences[0])
        out = self.msa_store.extract(self.container, self.kind, [key],
                                     self.run_dir / "out")
        self.assertEqual(out[key].read_text(), f"101,0\n-,{self.sequences[0]}\n")

    def test_a_batch_extracts_only_what_it_needs(self):
        """Peak proportional to the batch, not the run -- the whole point.
        Both sequences are cached; subdirectory 00 uses one."""
        import yaml as pyyaml

        self._pack_all()
        out = M.materialize_subdir(self.run_dir, "00", self.dest)
        case = pyyaml.safe_load((out / "0_DB1_T1_P.yaml").read_text())
        msa = [e["protein"]["msa"] for e in case["sequences"] if "protein" in e][0]

        self.assertTrue(Path(msa).is_file(), msa)
        self.assertEqual(len(list((self.dest / "msa").glob("*.csv"))), 1,
                         "a batch pulled more of the cache than it needed")

    def test_a_loose_cache_still_wins_when_present(self):
        """A run that kept loose files must not be made to go through a
        container that does not exist, and the two must not disagree."""
        cache = self.run_dir / "msa_cache"
        cache.mkdir()
        key = self.msa_key(self.sequences[0])
        (cache / f"{key}.csv").write_text("loose\n")

        import yaml as pyyaml

        out = M.materialize_subdir(self.run_dir, "00", self.dest)
        case = pyyaml.safe_load((out / "0_DB1_T1_P.yaml").read_text())
        msa = [e["protein"]["msa"] for e in case["sequences"] if "protein" in e][0]
        self.assertEqual(Path(msa).read_text(), "loose\n")

    def test_a_missing_entry_is_no_msa_rather_than_a_crash(self):
        """A sequence whose MSA failed to compute still has to produce a
        case; Stage B excludes it separately, by target."""
        import yaml as pyyaml

        self._pack_all()
        # Remove the one this batch needs.
        import sqlite3
        db = sqlite3.connect(str(self.container))
        db.execute("DELETE FROM structures WHERE target_id = ?",
                   (self.msa_key(self.sequences[0]),))
        db.commit(); db.close()

        out = M.materialize_subdir(self.run_dir, "00", self.dest)
        case = pyyaml.safe_load((out / "0_DB1_T1_P.yaml").read_text())
        protein = [e["protein"] for e in case["sequences"] if "protein" in e][0]
        self.assertIsNone(protein.get("msa"))


class RunnerScriptTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _script(self, **kwargs):
        from ln3d_pipeline.framework.meta_farm_integration import MetaFarmIntegration

        path = self.work / "single_case.sh"
        MetaFarmIntegration.create_batch_case_script(
            output_path=str(path), out_dir=str(self.work / "out"), **kwargs
        )
        return path.read_text()

    def test_the_runner_rebuilds_into_node_local_storage(self):
        """$SLURM_TMPDIR is the point: a rebuilt batch is not merely deleted
        afterwards, it never counts against the shared quota at all."""
        script = self._script(materialize_run_dir="/runs/x")
        self.assertIn("materialize.py", script)
        self.assertIn("SLURM_TMPDIR", script)
        self.assertIn("--run-dir /runs/x", script)
        self.assertIn("MATERIALIZE_FAILED", script)

    def test_the_rebuilt_batch_is_removed_when_the_case_ends(self):
        """A metajob runs many batches in sequence, so without this they
        accumulate on the node for the job's whole walltime."""
        script = self._script(materialize_run_dir="/runs/x")
        self.assertIn('rm -rf "$BATCH_INPUT_ROOT"', script)

    def test_the_default_runner_is_unchanged(self):
        script = self._script()
        self.assertNotIn("materialize.py", script)
        self.assertNotIn("BATCH_INPUT_ROOT", script)

    def test_every_reason_code_the_runner_emits_is_mapped(self):
        """retry_policy.decide raises on an unmapped code, so an unmapped
        one does not degrade to a guess -- it stops Stage C dead."""
        import re

        from ln3d_pipeline.config.retry_policy import REASON_DECISIONS

        script = self._script(materialize_run_dir="/runs/x", output_format="sqlite")
        emitted = set(re.findall(r">> STATUSES/status[^\n]*", script))
        codes = set(re.findall(r"echo \$ID \d+ ([A-Z_]+)", script))
        self.assertTrue(codes, f"no reason codes found in {emitted}")
        for code in codes:
            self.assertIn(code, REASON_DECISIONS)


if __name__ == "__main__":
    unittest.main()
