"""
Tests for the AlphaFold2 connector (paper section 2.4).

No GPU and no AlphaFold2 installation. What is tested here is the part that
can be wrong without either: the MSA format bridge, the refusals, and the
availability probe.

The MSA tests matter more than they look. a3m encodes insertions relative to
the query as **lowercase letters**, and AlphaFold2 derives its deletion
matrix from that casing. A conversion that upper-cased everything would
still produce a valid a3m that AlphaFold2 reads without complaint and folds
slightly worse, with nothing in any log to say so.

Run from the repository root, inside this project's venv:

    python -m unittest tests.test_alphafold -v
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline.connectors.alphafold import (
    check_alignment_widths,
    paired_a3m,
    read_msa_csv,
    MSA_MODE_NATIVE,
    MSA_MODE_REUSE,
    AlphaFold2Predictor,
    UnsupportedByAlphaFold,
    a3m_is_lossless,
    msa_csv_to_a3m,
)

# A query plus two homologues. The second homologue carries lowercase
# insertions, which is the detail the round-trip test exists for.
#
# Every key is -1, as a real monomer alignment's is: the column is
# ColabFold's taxonomy pairing key, not a row index, and nothing pairs in a
# single-chain alignment. Using 0/1/2 here would have made the fixture agree
# with an assumption real files do not share.
# Every row spans the same 22 alignment columns: gaps count, lowercase
# insertions do not. An earlier version of this fixture was ragged, and
# because a3m_is_lossless only compares the set of sequences it passed
# anyway -- the flaw surfaced only when real AlphaFold2 tried to stack the
# rows into an array. Hence check_alignment_widths, and hence this comment.
MSA_CSV = (
    "key,sequence\n"
    "-1,MKTAYIAKQRQISFVKSHFSRQ\n"        # query: 22 columns
    "-1,MKTAYIAKQR---FVKSHFSRQ\n"        # 19 residues + 3 gaps = 22
    "-1,MKTaaAYIAKQRQISFVKSHFSRQ\n"      # 22 columns + 2 insertions
)


def write_csv(directory: Path, text: str = MSA_CSV) -> Path:
    path = directory / "abc123.csv"
    path.write_text(text)
    return path


class ConversionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_every_sequence_is_carried_across(self):
        csv_path = write_csv(self.dir)
        a3m = self.dir / "out.a3m"
        written = msa_csv_to_a3m(csv_path, a3m)
        self.assertEqual(written, 3)
        self.assertEqual(a3m.read_text().count(">"), 3)

    def test_lowercase_insertions_survive(self):
        """The deletion matrix AlphaFold2 builds comes from this casing. Flatten
        it and the prediction degrades silently."""
        csv_path = write_csv(self.dir)
        a3m = self.dir / "out.a3m"
        msa_csv_to_a3m(csv_path, a3m)
        self.assertIn("MKTaaAYIAKQRQISFVKSHFSRQ", a3m.read_text())

    def test_the_round_trip_is_lossless(self):
        csv_path = write_csv(self.dir)
        a3m = self.dir / "out.a3m"
        msa_csv_to_a3m(csv_path, a3m)
        self.assertTrue(a3m_is_lossless(csv_path, a3m))

    def test_the_query_keeps_its_place_at_the_front(self):
        """AlphaFold2 folds the first sequence in an a3m, so the row order
        of the cache file is load-bearing."""
        csv_path = write_csv(self.dir)
        a3m = self.dir / "out.a3m"
        msa_csv_to_a3m(csv_path, a3m, query_name="P00698")
        lines = a3m.read_text().splitlines()
        self.assertTrue(lines[0].startswith(">P00698"))
        self.assertEqual(lines[1], "MKTAYIAKQRQISFVKSHFSRQ")

    def test_a_gapped_first_row_is_refused_rather_than_folded(self):
        """The failure this guards against is silent. If the first row is an
        aligned homologue rather than the query, AlphaFold2 does not
        complain -- it returns a confident structure of the wrong protein.
        A query cannot contain gaps, since it is what the rest is aligned
        to, so that is the check."""
        csv_path = write_csv(
            self.dir, "key,sequence\n-1,MKTAYIAKQR---FVKSHFSRQ\n-1,MKTAYIAKQRQISFVKSHFSRQ\n"
        )
        with self.assertRaises(UnsupportedByAlphaFold) as caught:
            msa_csv_to_a3m(csv_path, self.dir / "out.a3m")
        self.assertIn("wrong protein", str(caught.exception))

    def test_an_empty_cache_file_is_refused(self):
        csv_path = write_csv(self.dir, "key,sequence\n")
        with self.assertRaises(UnsupportedByAlphaFold):
            msa_csv_to_a3m(csv_path, self.dir / "out.a3m")

    def test_the_pairing_key_is_carried_into_the_headers(self):
        """Dropping it would make the conversion one-way, and multimer
        pairing still needs it."""
        csv_path = write_csv(
            self.dir, "key,sequence\n-1,MKTAYIAKQRQISFVKSHFSRQ\n4577,MKTAYIAKQR---FVKSHFSRQ\n"
        )
        a3m = self.dir / "out.a3m"
        msa_csv_to_a3m(csv_path, a3m)
        self.assertIn("key=4577", a3m.read_text())

    def test_blank_rows_are_dropped_rather_than_written_as_empty_records(self):
        csv_path = write_csv(
            self.dir, "key,sequence\n-1,MKTAYIAKQRQISFVKSHFSRQ\n-1,\n-1,MKTAYIAKQR---FVKSHFSRQ\n"
        )
        a3m = self.dir / "out.a3m"
        self.assertEqual(msa_csv_to_a3m(csv_path, a3m), 2)


class RealCacheTest(unittest.TestCase):
    """The same round trip against a real cached alignment, if one is here.

    Skipped rather than failed where there is none, so the suite still runs
    on a clean clone -- but on this cluster it exercises alignments of
    thousands of rows, which is where a conversion bug would actually show.
    """

    def test_a_real_alignment_survives_the_round_trip(self):
        roots = [Path.home() / "projects/your-slurm-account/Serag/envs/boltz"]
        found = None
        for root in roots:
            if not root.is_dir():
                continue
            for candidate in root.rglob("msa/*.csv"):
                found = candidate
                break
            if found:
                break
        if found is None:
            self.skipTest("no cached MSA on this machine")

        with TemporaryDirectory() as tmp:
            a3m = Path(tmp) / "real.a3m"
            rows = msa_csv_to_a3m(found, a3m)
            self.assertGreater(rows, 1)
            self.assertTrue(
                a3m_is_lossless(found, a3m),
                f"conversion of {found} lost or altered a sequence",
            )


class SupportTest(unittest.TestCase):
    def setUp(self):
        self.af2 = AlphaFold2Predictor()

    def test_a_protein_is_supported(self):
        ok, why = self.af2.supports("protein")
        self.assertTrue(ok)
        self.assertEqual(why, "")

    def test_a_small_molecule_is_not_and_says_why(self):
        ok, why = self.af2.supports("small_molecule")
        self.assertFalse(ok)
        self.assertIn("proteins only", why)
        self.assertIn("Boltz-2", why, "it should say what to use instead")

    def test_nucleic_acids_are_not_supported(self):
        for kind in ("dna", "rna"):
            with self.subTest(kind=kind):
                self.assertFalse(self.af2.supports(kind)[0])

    def test_an_unknown_msa_mode_is_refused(self):
        ok, why = self.af2.supports("protein", msa_mode="telepathy")
        self.assertFalse(ok)
        self.assertIn("reuse", why)
        self.assertIn("native", why)

    def test_both_documented_msa_modes_are_accepted(self):
        for mode in (MSA_MODE_REUSE, MSA_MODE_NATIVE):
            with self.subTest(mode=mode):
                self.assertTrue(self.af2.supports("protein", msa_mode=mode)[0])


class AvailabilityTest(unittest.TestCase):
    def test_a_missing_venv_is_reported_not_raised(self):
        from ln3d_pipeline.config import cluster_settings

        saved = cluster_settings.ALPHAFOLD2_VENV
        cluster_settings.ALPHAFOLD2_VENV = "/nonexistent/af2"
        try:
            report = AlphaFold2Predictor().availability()
            self.assertFalse(report.installed)
            self.assertIn("virtualenv", report.detail)
        finally:
            cluster_settings.ALPHAFOLD2_VENV = saved

    def test_the_remedy_warns_against_the_shared_venv(self):
        """The conflict is real and not obvious: alphafold pins numpy~=1.21
        and Boltz-2 here runs on 1.26. Someone installing it into this
        project's venv would break Boltz."""
        remedy = AlphaFold2Predictor().availability().remedy
        self.assertIn("numpy", remedy)
        self.assertIn("--no-index", remedy, "it is wheelhouse-only, not on PyPI")

    def test_databases_are_only_required_in_native_mode(self):
        """The default mode reads no database at all, so a missing one must
        not be reported as a problem."""
        from ln3d_pipeline.config import cluster_settings

        saved = cluster_settings.ALPHAFOLD2_DATABASES
        cluster_settings.ALPHAFOLD2_DATABASES = "/nonexistent/dbs"
        try:
            af2 = AlphaFold2Predictor()
            reuse = list(af2.missing_requirements(MSA_MODE_REUSE))
            native = list(af2.missing_requirements(MSA_MODE_NATIVE))
            self.assertFalse([m for m in reuse if "databases" in m])
            self.assertTrue([m for m in native if "databases" in m])
        finally:
            cluster_settings.ALPHAFOLD2_DATABASES = saved


class ResourcesTest(unittest.TestCase):
    def test_it_asks_for_a_gpu(self):
        self.assertIsNotNone(AlphaFold2Predictor().resources().gpu_spec)

    def test_it_does_not_simply_inherit_boltz_resources(self):
        """Different model, different footprint. Copying Boltz-2's 250 G
        request would hold memory AlphaFold2 does not use and queue the job
        behind nodes that cannot grant it."""
        from ln3d_pipeline.connectors import PREDICTORS

        af2 = AlphaFold2Predictor().resources()
        boltz = PREDICTORS["boltz"].resources()
        self.assertNotEqual(af2.mem, boltz.mem)


if __name__ == "__main__":
    unittest.main()


class PairedMsaTest(unittest.TestCase):
    """Multimer pairing -- the question step 1 left open.

    AlphaFold2-multimer infers which chains touch by seeing how their
    alignments co-vary within an organism. Hand it unpaired alignments and
    it still returns a confident structure, built without the one signal
    that makes multimer prediction work. So this is not cosmetic.

    Verified against real AlphaFold2 on a real two-chain case: the paired
    file parsed to a 228-residue concatenated query (112 + 116) with exactly
    6,077 paired rows, matching the 6,077 pairing keys the two cached
    alignments share.
    """

    #: Two chains, 4 columns each. Keys 7 and 9 appear in both and pair;
    #: key 5 is in chain A only; -1 never pairs.
    CHAIN_A = [("-1", "MKTA"), ("7", "MK-A"), ("9", "MKTV"), ("5", "M--A"), ("-1", "MKTT")]
    CHAIN_B = [("-1", "WYPQ"), ("9", "WY-Q"), ("7", "WYPR"), ("-1", "W--Q")]

    def paired(self):
        return paired_a3m([self.CHAIN_A, self.CHAIN_B], ["A", "B"])

    def test_the_header_declares_each_chain_width(self):
        """ColabFold's `#lengths<TAB>cardinalities` line, which is how a
        reader knows where one chain's slot ends and the next begins."""
        self.assertEqual(self.paired().splitlines()[0], "#4,4\t1,1")

    def test_the_queries_are_concatenated_first(self):
        self.assertEqual(self.paired().splitlines()[2], "MKTAWYPQ")

    def test_rows_sharing_a_key_are_paired(self):
        lines = self.paired().splitlines()
        paired_rows = {lines[i + 1] for i, l in enumerate(lines) if l.startswith(">pair_")}
        self.assertIn("MK-AWYPR", paired_rows, "key 7: chain A's row beside chain B's")
        self.assertIn("MKTVWY-Q", paired_rows, "key 9")
        self.assertEqual(len(paired_rows), 2)

    def test_an_unpaired_row_gets_gaps_in_the_other_chains_slot(self):
        """Not omitted and not silently dropped: AlphaFold2 reads the slot
        positionally, so the width has to be held open."""
        lines = self.paired().splitlines()
        rows = {lines[i + 1] for i, l in enumerate(lines) if "_unpaired_" in l}
        self.assertIn("M--A----", rows, "chain A's key-5 row, unmatched in B")
        self.assertIn("MKTT----", rows, "chain A's -1 row")
        self.assertIn("----W--Q", rows, "chain B's -1 row")

    def test_a_key_in_only_one_chain_does_not_pair(self):
        text = self.paired()
        self.assertNotIn(">pair_5", text)

    def test_every_row_is_the_full_concatenated_width(self):
        """The failure mode this prevents is a numpy error from inside
        AlphaFold2 that names neither the file nor the row."""
        lines = self.paired().splitlines()[1:]
        widths = {len(l) for l in lines if not l.startswith(">")}
        self.assertEqual(widths, {8})

    def test_insertions_do_not_count_toward_a_chains_width(self):
        """Lowercase is an insertion between columns, so it must not widen
        the slot -- otherwise every later chain is shifted."""
        a = [("-1", "MKTA"), ("-1", "MKxxTA")]
        text = paired_a3m([a, self.CHAIN_B], ["A", "B"])
        self.assertEqual(text.splitlines()[0], "#4,4\t1,1")

    def test_a_ragged_alignment_is_refused_with_a_useful_message(self):
        ragged = [("-1", "MKTA"), ("-1", "MKT")]
        with self.assertRaises(UnsupportedByAlphaFold) as caught:
            paired_a3m([ragged])
        self.assertIn("ragged", str(caught.exception))
        self.assertIn("columns", str(caught.exception))

    def test_width_checking_accepts_a_consistent_alignment(self):
        self.assertEqual(check_alignment_widths(self.CHAIN_A), 4)


class RealPairedCacheTest(unittest.TestCase):
    """The pairing reconstruction against real cached alignments."""

    def test_two_real_chains_pair_on_their_shared_keys(self):
        base = Path.home() / "projects/your-slurm-account/Serag/envs/boltz/test/boltz_results_multimer/msa"
        first, second = base / "multimer_0.csv", base / "multimer_1.csv"
        if not (first.is_file() and second.is_file()):
            self.skipTest("no cached multimer alignment on this machine")

        chains = [read_msa_csv(first), read_msa_csv(second)]
        text = paired_a3m(chains, ["A", "B"])
        widths = [len(r[0][1]) for r in [chains[0], chains[1]]]

        self.assertEqual(text.splitlines()[0], f"#{widths[0]},{widths[1]}\t1,1")
        shared = ({k for k, _ in chains[0][1:] if k != "-1"}
                  & {k for k, _ in chains[1][1:] if k != "-1"})
        self.assertEqual(text.count(">pair_"), len(shared))
        self.assertGreater(len(shared), 1000, "these two chains share thousands of keys")
