"""
Output aggregation: storing structures without exhausting the file count.

Every backend is held to the same contract, because the whole point of the
interface is that a run can switch between them and get the same answers.
"""

import sqlite3
import unittest
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline import aggregate as A

CIF = b"data_TEST\n_entry.id TEST\nATOM 1 N . ALA A 1 1 0.0 0.0 0.0\n"


class ContractTest(unittest.TestCase):
    """The same behaviour from every backend.

    Run against all three rather than only the default: an interface with
    one real implementation is a guess dressed up as a design, and the
    `files` backend exists precisely so the comparison stays honest.
    """

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.source = self.work / "model.cif"
        self.source.write_bytes(CIF)

    def tearDown(self):
        self._tmp.cleanup()

    def _container(self, kind):
        return self.work / {A.SQLITE: "s.sqlite", A.ZIP: "s.zip",
                            A.FILES: "loose"}[kind]

    def test_a_structure_round_trips_byte_for_byte(self):
        for kind in A.FORMATS:
            with self.subTest(kind=kind):
                with A.open_aggregator(kind, self._container(kind)) as store:
                    store.write(("DB1", "P1"), self.source)
                with A.open_aggregator(kind, self._container(kind)) as store:
                    self.assertEqual(store.read(("DB1", "P1")), CIF)

    def test_an_apo_case_with_no_ligand_round_trips(self):
        """Phase 19 made these real, and they key on an empty ligand id."""
        for kind in A.FORMATS:
            with self.subTest(kind=kind):
                with A.open_aggregator(kind, self._container(kind)) as store:
                    store.write(("", "P1"), self.source)
                with A.open_aggregator(kind, self._container(kind)) as store:
                    self.assertEqual(store.read(("", "P1")), CIF)

    def test_a_missing_pair_raises_rather_than_returning_empty(self):
        """Returning b'' would be read as a structure with no atoms."""
        for kind in A.FORMATS:
            with self.subTest(kind=kind):
                with A.open_aggregator(kind, self._container(kind)) as store:
                    with self.assertRaises(A.AggregateError):
                        store.read(("NOPE", "P1"))

    def test_an_empty_file_is_never_stored(self):
        empty = self.work / "empty.cif"
        empty.write_text("   \n")
        for kind in A.FORMATS:
            with self.subTest(kind=kind):
                with A.open_aggregator(kind, self._container(kind)) as store:
                    with self.assertRaises(A.AggregateError):
                        store.write(("DB1", "P1"), empty)

    def test_pairs_lists_what_was_written(self):
        for kind in A.FORMATS:
            with self.subTest(kind=kind):
                with A.open_aggregator(kind, self._container(kind)) as store:
                    store.write(("DB1", "P1"), self.source)
                    store.write(("DB2", "P2"), self.source)
                with A.open_aggregator(kind, self._container(kind)) as store:
                    self.assertEqual(set(store.pairs()),
                                     {("DB1", "P1"), ("DB2", "P2")})

    def test_an_unknown_format_is_refused(self):
        with self.assertRaises(A.AggregateError):
            A.open_aggregator("hdf5", self.work / "x")


class SqliteSpecificsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.db = self.work / "s.sqlite"
        self.source = self.work / "model.cif"
        self.source.write_bytes(CIF * 50)

    def tearDown(self):
        self._tmp.cleanup()

    def test_content_is_actually_compressed(self):
        """Structures are text and compress about fivefold. Storing them
        raw would waste most of the space the container was meant to save."""
        with A.open_aggregator(A.SQLITE, self.db) as store:
            stored = store.write(("DB1", "P1"), self.source)
        blob = sqlite3.connect(str(self.db)).execute(
            "SELECT content FROM structures"
        ).fetchone()[0]
        self.assertLess(len(blob), stored.bytes / 2)

    def test_a_damaged_blob_is_detected_rather_than_returned(self):
        """Why sha256 is stored at all: a truncated blob otherwise reads as
        a shorter, syntactically fine structure."""
        with A.open_aggregator(A.SQLITE, self.db) as store:
            store.write(("DB1", "P1"), self.source)
        db = sqlite3.connect(str(self.db))
        db.execute("UPDATE structures SET content = ?",
                   (zlib.compress(b"data_TRUNCATED\n"),))
        db.commit()
        db.close()
        with A.open_aggregator(A.SQLITE, self.db) as store:
            with self.assertRaises(A.AggregateError) as caught:
                store.read(("DB1", "P1"))
        self.assertIn("damaged", str(caught.exception))

    def test_each_write_is_committed(self):
        """A farm job can be killed by walltime at any moment. An
        uncommitted batch is a case that ran, cost GPU time, and left
        nothing behind."""
        store = A.open_aggregator(A.SQLITE, self.db)
        store.write(("DB1", "P1"), self.source)
        # Read through a *separate* connection, without closing the writer.
        rows = sqlite3.connect(str(self.db)).execute(
            "SELECT COUNT(*) FROM structures"
        ).fetchone()[0]
        store.close()
        self.assertEqual(rows, 1)

    def test_rewriting_a_pair_replaces_it(self):
        with A.open_aggregator(A.SQLITE, self.db) as store:
            store.write(("DB1", "P1"), self.source)
            store.write(("DB1", "P1"), self.source)
            self.assertEqual(len(list(store.pairs())), 1)


class ZipSpecificsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.archive = self.work / "s.zip"
        self.source = self.work / "model.cif"
        self.source.write_bytes(CIF * 50)

    def tearDown(self):
        self._tmp.cleanup()

    def test_entries_are_deflated_not_merely_stored(self):
        """zipfile's default is ZIP_STORED -- no compression at all -- which
        is a silent way to use five times more space than needed."""
        import zipfile

        with A.open_aggregator(A.ZIP, self.archive) as store:
            store.write(("DB1", "P1"), self.source)
        with zipfile.ZipFile(self.archive) as archive:
            info = archive.infolist()[0]
        self.assertEqual(info.compress_type, zipfile.ZIP_DEFLATED)
        self.assertLess(info.compress_size, info.file_size / 2)

    def test_zip64_is_enabled(self):
        """400,000 entries is far past the classic 65,535 limit, and the
        failure arrives only once the archive is already huge."""
        import zipfile

        with A.open_aggregator(A.ZIP, self.archive) as store:
            self.assertTrue(store._zip._allowZip64)


class MergeTest(unittest.TestCase):
    """Many writers during a run, one artefact after it.

    The same shape as combine_results.py merging per-metajob CSVs, because
    consolidation runs inside the farm and a single shared container would
    mean lock contention or corruption.
    """

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.source = self.work / "model.cif"
        self.source.write_bytes(CIF)

    def tearDown(self):
        self._tmp.cleanup()

    def _per_writer(self, kind, count=3):
        names = []
        for index in range(count):
            path = self.work / f"part{index}.{kind}"
            with A.open_aggregator(kind, path) as store:
                store.write((f"DB{index}", f"P{index}"), self.source)
            names.append(path)
        return names

    def test_every_backend_merges_without_loss(self):
        for kind in (A.SQLITE, A.ZIP):
            with self.subTest(kind=kind):
                parts = self._per_writer(kind)
                merged = self.work / f"all.{kind}"
                A.merge(kind, parts, merged)
                with A.open_aggregator(kind, merged) as store:
                    self.assertEqual(len(list(store.pairs())), 3)
                    self.assertEqual(store.read(("DB1", "P1")), CIF)

    def test_merging_nothing_is_not_an_error(self):
        """A run where no case produced a structure still reaches Stage D."""
        merged = self.work / "all.sqlite"
        self.assertEqual(A.merge(A.SQLITE, [], merged), 0)


class LocatorTest(unittest.TestCase):
    """final_results.csv must keep pointing at something openable."""

    def test_a_locator_round_trips(self):
        text = A.locator(A.SQLITE, "/runs/x/structures.sqlite", ("DB1", "P1"))
        container, pair = A.parse_locator(text)
        self.assertEqual(container, "/runs/x/structures.sqlite")
        self.assertEqual(pair, ("DB1", "P1"))

    def test_an_apo_locator_round_trips(self):
        text = A.locator(A.ZIP, "/runs/x/structures.zip", ("", "P1"))
        container, pair = A.parse_locator(text)
        self.assertEqual(pair, ("", "P1"))

    def test_a_plain_path_is_still_a_valid_locator(self):
        """The files backend keeps today's behaviour, so old results files
        and old tooling keep resolving."""
        container, pair = A.parse_locator("/runs/x/cif/DB1_P1.cif")
        self.assertEqual(container, "/runs/x/cif/DB1_P1.cif")
        self.assertIsNone(pair)


if __name__ == "__main__":
    unittest.main()
