"""
The MSA cache as a container, and the format an alignment keeps inside it.

At scale the cache has to stop being one file per sequence, so it is packed
into a SQLite or zip container the same way structures are. A container has
no room for a suffix, which is fine for structures -- `cif` and `pdb` are
told apart from their bytes -- but not for alignments, because the two
formats here are *not* interchangeable at predict time: Boltz picks its
parser from the file's extension. An `.a3m` written back out as `.csv` is
either a parse error or, worse, a silent misread.

The store hardcoded `csv` on the way in and `.csv` on the way out. With the
ColabFold server, which writes csv, nothing was wrong. With the local
MMseqs2 search, which writes a3m, every alignment in a packed cache came
back under the wrong name -- and the container format is exactly what a
large run needs, so the two features were broken precisely in combination.

Run from the repository root, inside this project's venv:

    python -m unittest tests.test_msa_store -v
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline import aggregate, msa_store

A3M_BODY = ">101\nMKVLWAALLVTFLAGCAKA\n>102\nMKVLWAALLVTFLAGCAKA\n"
CSV_BODY = "key,sequence\n101,MKVLWAALLVTFLAGCAKA\n"


class MsaContainerRoundTripTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.run_dir = Path(self._tmp.name)
        self.loose = self.run_dir / "msa_cache"
        self.loose.mkdir()
        self.out = self.run_dir / "extracted"

    def tearDown(self):
        self._tmp.cleanup()

    def _pack(self, key, body, suffix, kind=aggregate.SQLITE):
        path = self.loose / f"{key}.{suffix}"
        path.write_text(body)
        container = msa_store.container_path(self.run_dir, kind)
        msa_store.pack(container, kind, key, path)
        return container

    def test_an_a3m_comes_back_as_an_a3m(self):
        """D-07. Boltz chooses its parser by extension, so the name matters."""
        container = self._pack("abc123", A3M_BODY, "a3m")

        written = msa_store.extract(
            container, aggregate.SQLITE, ["abc123"], self.out
        )

        path = written["abc123"]
        self.assertEqual(path.suffix, ".a3m")
        self.assertEqual(path.read_text(), A3M_BODY)

    def test_a_csv_still_comes_back_as_a_csv(self):
        """The format that already worked must keep working."""
        container = self._pack("def456", CSV_BODY, "csv")

        written = msa_store.extract(
            container, aggregate.SQLITE, ["def456"], self.out
        )

        path = written["def456"]
        self.assertEqual(path.suffix, ".csv")
        self.assertEqual(path.read_text(), CSV_BODY)

    def test_a_cache_holding_both_formats_keeps_them_apart(self):
        """A cache can hold both if a run changed provider."""
        container = self._pack("aaa", A3M_BODY, "a3m")
        self._pack("ccc", CSV_BODY, "csv")

        written = msa_store.extract(
            container, aggregate.SQLITE, ["aaa", "ccc"], self.out
        )

        self.assertEqual(written["aaa"].suffix, ".a3m")
        self.assertEqual(written["ccc"].suffix, ".csv")
        self.assertEqual(written["aaa"].read_text(), A3M_BODY)
        self.assertEqual(written["ccc"].read_text(), CSV_BODY)

    def test_the_loose_copy_is_removed_only_after_it_reads_back(self):
        """Unchanged behaviour, asserted because packing deletes the original."""
        container = self._pack("abc123", A3M_BODY, "a3m")
        self.assertFalse((self.loose / "abc123.a3m").exists())
        self.assertIn("abc123", msa_store.have(container, aggregate.SQLITE))

    def test_an_extracted_alignment_is_found_by_the_normal_lookup(self):
        """The point of extracting: the patcher must then find it.

        This is the join between D-07 and D-06 -- a correct container is of
        no use if what comes out of it is not what the patcher looks for.
        """
        from ln3d_pipeline.framework.msa_handler import msa_key, precomputed_msa_path

        sequence = "MKVLWAALLVTFLAGCAKA"
        key = msa_key(sequence)
        container = self._pack(key, A3M_BODY, "a3m")
        msa_store.extract(container, aggregate.SQLITE, [key], self.out)

        found = precomputed_msa_path(str(self.out), sequence)
        self.assertTrue(Path(found).is_file(), f"{found} was not found")
        self.assertTrue(found.endswith(".a3m"))

    def test_a_zip_container_behaves_the_same(self):
        """Both container backends, since either can be selected."""
        container = self._pack("zzz", A3M_BODY, "a3m", kind=aggregate.ZIP)

        written = msa_store.extract(
            container, aggregate.ZIP, ["zzz"], self.out
        )

        self.assertEqual(written["zzz"].suffix, ".a3m")
        self.assertEqual(written["zzz"].read_text(), A3M_BODY)


if __name__ == "__main__":
    unittest.main()
