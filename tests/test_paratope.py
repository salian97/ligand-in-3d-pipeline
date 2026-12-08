"""
Paratope resolution: the three sources and their precedence.

The parsing tests use output captured verbatim from the real tools, because
both formats are logs rather than documented interfaces and a hand-written
approximation would pass while the real thing failed.
"""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline.connectors import paratope as P
from ln3d_pipeline.config import cluster_settings

#: Captured verbatim from `haddock3-restraints calc_accessibility <pdb>
#: --cutoff 0.4` with haddock3 2026.11.0 on 2026-12-08.
REAL_ACCESSIBILITY_OUTPUT = """\
08/12/2026 18:11:59 L116 INFO - Calculate accessibility...
08/12/2026 18:11:59 L227 INFO - Chain: A - 112 residues
08/12/2026 18:11:59 L236 INFO - Applying cutoff to side_chain_rel - 0.4
08/12/2026 18:11:59 L248 INFO - Chain A - 1,2,3,4,5,28,29,31,32,33,95,96,97,112
"""

HADDOCK3_VENV = Path(cluster_settings.HADDOCK3_VENV).expanduser()
HAVE_HADDOCK3 = (HADDOCK3_VENV / "bin" / "haddock3-restraints").is_file()


class AccessibilityParsingTest(unittest.TestCase):
    def test_the_answer_line_is_read(self):
        found = P.parse_accessibility(REAL_ACCESSIBILITY_OUTPUT)
        self.assertEqual(
            found["A"], [1, 2, 3, 4, 5, 28, 29, 31, 32, 33, 95, 96, 97, 112]
        )

    def test_the_summary_line_is_not_mistaken_for_the_answer(self):
        """`Chain: A - 112 residues` appears first and means something else.

        Matching it would silently give a one-residue paratope consisting of
        the chain's length, which is not obviously wrong when you read it.
        """
        found = P.parse_accessibility(REAL_ACCESSIBILITY_OUTPUT)
        self.assertEqual(list(found), ["A"])
        self.assertNotIn(112, found["A"][:1])
        self.assertGreater(len(found["A"]), 1)

    def test_nothing_is_invented_from_unrelated_output(self):
        self.assertEqual(P.parse_accessibility("INFO - starting\nDone.\n"), {})


class ProABC2ParsingTest(unittest.TestCase):
    """ProABC-2 writes heavy-pred.csv / light-pred.csv with Chothia,
    Sequence, pt, hb, hy -- plus PDB_resid in --structure mode."""

    def _write(self, directory, rows, fields):
        path = Path(directory) / "heavy-pred.csv"
        with open(path, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return path

    def test_only_residues_above_the_threshold_are_kept(self):
        with TemporaryDirectory() as tmp:
            path = self._write(tmp, [
                {"Chothia": "31", "Sequence": "S", "pt": "0.91", "hb": "0.2", "hy": "0.1"},
                {"Chothia": "32", "Sequence": "Y", "pt": "0.12", "hb": "0.0", "hy": "0.0"},
                {"Chothia": "33", "Sequence": "W", "pt": "0.40", "hb": "0.1", "hy": "0.3"},
            ], ["Chothia", "Sequence", "pt", "hb", "hy"])
            self.assertEqual(P.read_proabc2_predictions(path, threshold=0.4), [31, 33])

    def test_pdb_numbering_is_preferred_over_chothia(self):
        """The whole reason to run ProABC-2 in --structure mode.

        Using Chothia when PDB_resid is present would mean renumbering
        between the predictor and the restraints file, and that is where an
        off-by-one stops being a crash and becomes a different complex.
        """
        with TemporaryDirectory() as tmp:
            path = self._write(tmp, [
                {"Chothia": "31", "PDB_resid": "131", "Sequence": "S",
                 "pt": "0.9", "hb": "0", "hy": "0"},
            ], ["Chothia", "PDB_resid", "Sequence", "pt", "hb", "hy"])
            self.assertEqual(P.read_proabc2_predictions(path), [131])

    def test_an_insertion_code_keeps_its_number(self):
        with TemporaryDirectory() as tmp:
            path = self._write(tmp, [
                {"Chothia": "100A", "Sequence": "G", "pt": "0.8", "hb": "0", "hy": "0"},
            ], ["Chothia", "Sequence", "pt", "hb", "hy"])
            self.assertEqual(P.read_proabc2_predictions(path), [100])

    def test_a_file_that_is_not_proabc2_output_is_refused(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "heavy-pred.csv"
            path.write_text("a,b\n1,2\n")
            with self.assertRaises(P.ParatopeUnavailable) as caught:
                P.read_proabc2_predictions(path)
            self.assertIn("pt", str(caught.exception))

    def test_a_missing_file_is_refused_rather_than_read_as_empty(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaises(P.ParatopeUnavailable):
                P.read_proabc2_predictions(Path(tmp) / "absent.csv")


class NumberingGuardTest(unittest.TestCase):
    def test_fv_numbering_is_accepted(self):
        self.assertTrue(P.looks_antibody_numbered([1, 26, 52, 95, 113]))

    def test_sequential_construct_numbering_is_rejected(self):
        """The silent failure this guard exists for: a structure numbered
        1..N from the construct's first residue, where CDR ranges would pick
        arbitrary positions and nothing would look wrong."""
        self.assertFalse(P.looks_antibody_numbered(list(range(1, 400))))

    def test_an_empty_chain_is_not_numbered(self):
        self.assertFalse(P.looks_antibody_numbered([]))


class PrecedenceTest(unittest.TestCase):
    def test_the_input_column_wins_and_runs_no_predictor(self):
        """If this ever invoked a predictor it would be both slower and
        wrong: a curator who filled the column has already decided."""
        result = P.resolve_paratope(
            {"Paratope Residues": "31-33, 52"},
            structure=None,      # would raise if the column were ignored
        )
        self.assertEqual(result.residues, [31, 32, 33, 52])
        self.assertEqual(result.source, P.FROM_INPUT)

    def test_no_column_and_no_structure_is_refused_clearly(self):
        with self.assertRaises(P.ParatopeUnavailable) as caught:
            P.resolve_paratope({})
        self.assertIn("no structure", str(caught.exception))

    def test_an_empty_paratope_is_never_returned_as_success(self):
        """An empty restraint set is blind docking, not a smaller job."""
        self.assertFalse(P.Paratope(residues=[], source=P.FROM_INPUT))

    def test_the_source_is_always_recorded(self):
        result = P.resolve_paratope({"Paratope Residues": "10"})
        self.assertTrue(result.source)
        self.assertTrue(result.detail)


class CdrSelectionTest(unittest.TestCase):
    def test_chothia_and_imgt_select_different_positions(self):
        """They are different conventions, so picking the wrong one silently
        shifts the paratope. Pinning that they differ guards against someone
        'simplifying' the table into one set of ranges."""
        chothia_h = set().union(*P.CDR_RANGES["chothia"]["H"])
        imgt_h = set().union(*P.CDR_RANGES["imgt"]["H"])
        self.assertNotEqual(chothia_h, imgt_h)

    def test_chothia_heavy_and_light_differ(self):
        """Chothia numbers heavy and light chains differently; IMGT does not.
        Collapsing them would move the light-chain CDRs."""
        self.assertNotEqual(
            set().union(*P.CDR_RANGES["chothia"]["H"]),
            set().union(*P.CDR_RANGES["chothia"]["L"]),
        )
        self.assertEqual(
            set().union(*P.CDR_RANGES["imgt"]["H"]),
            set().union(*P.CDR_RANGES["imgt"]["L"]),
        )

    def test_an_unknown_scheme_is_refused(self):
        with self.assertRaises(P.ParatopeUnavailable):
            P.cdr_paratope("x.pdb", scheme="kabat")


@unittest.skipUnless(HAVE_HADDOCK3, "haddock3 virtualenv not installed")
class RealHaddock3Test(unittest.TestCase):
    """Against the installed HADDOCK3, not a mock of it.

    calc_accessibility's output is a log, not a documented interface. A mock
    of it would agree with whatever the parser does and prove nothing; this
    fails if HADDOCK3 ever changes the line.
    """

    STRUCTURE = Path.home() / "scratch/af2-smoke/out/0__MONOMER/ranked_0.pdb"

    @unittest.skipUnless(STRUCTURE.is_file(), "smoke-test structure not present")
    def test_accessibility_is_read_from_the_real_tool(self):
        found = P.accessible_residues(self.STRUCTURE, cutoff=0.4)
        self.assertTrue(found, "calc_accessibility reported no chain")
        chain, residues = next(iter(found.items()))
        self.assertTrue(residues)
        self.assertTrue(all(isinstance(r, int) for r in residues))
        self.assertEqual(residues, sorted(set(residues)))


if __name__ == "__main__":
    unittest.main()
