"""
The HADDOCK3 case runner.

Parsing is where the silent errors live: HADDOCK score is **lower is
better**, the opposite of every confidence score elsewhere in this
pipeline, and a paired antibody's paratope spans two chains.
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline.connectors import haddock3_runner as R


class StructureListTest(unittest.TestCase):
    TSV = (
        "rank\tmodel_name\tscore\tcluster_id\n"
        "1\temref_3.pdb\t-28.40\t1\n"
        "2\temref_1.pdb\t-15.10\t2\n"
        "3\temref_7.pdb\t-2.30\t-\n"
    )

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_lower_scores_rank_better(self):
        """HADDOCK score is an energy: lower is better. Sorting it the way
        every other score in this pipeline sorts would report the worst
        model as the best, and nothing downstream would notice."""
        path = self.work / "clustfcc.tsv"
        path.write_text(self.TSV)
        rows = R.read_structure_list(path)
        self.assertEqual(rows[0]["model_name"], "emref_3.pdb")
        self.assertEqual(rows[0]["score"], -28.40)

    def test_unparseable_rows_are_skipped_not_guessed(self):
        path = self.work / "clustfcc.tsv"
        path.write_text(self.TSV + "4\tbroken.pdb\tNA\t1\n")
        self.assertEqual(len(R.read_structure_list(path)), 3)

    def test_the_last_ranked_stage_wins(self):
        """Models from a later stage have been refined; earlier ones have
        not. Taking the first directory found would report an unrefined
        model as the result."""
        for name, best in (("1_rigidbody", "rigid_9.pdb"), ("5_emref", "emref_3.pdb")):
            step = self.work / name
            step.mkdir()
            (step / "list.tsv").write_text(
                f"rank\tmodel_name\tscore\tcluster_id\n1\t{best}\t-10.0\t1\n"
            )
            (step / best).write_text("ATOM\n")
        found = R.find_best_model(self.work)
        self.assertEqual(found["step"], "5_emref")
        self.assertEqual(Path(found["structure_path"]).name, "emref_3.pdb")

    def test_a_run_with_no_ranked_models_is_a_failure_not_an_empty_result(self):
        (self.work / "1_rigidbody").mkdir()
        with self.assertRaises(R.CaseFailure) as caught:
            R.find_best_model(self.work)
        self.assertEqual(caught.exception.reason, "NO_OUTPUT")


class ChainTest(unittest.TestCase):
    PDB = (
        "ATOM      1  N   GLN A  31      0.0  0.0  0.0\n"
        "ATOM      2  CA  GLN A  31      0.0  0.0  0.0\n"
        "ATOM      3  N   ASP B  50      0.0  0.0  0.0\n"
        "ATOM      4  N   TYR B  51      0.0  0.0  0.0\n"
    )

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.pdb = self.work / "ab.pdb"
        self.pdb.write_text(self.PDB)

    def tearDown(self):
        self._tmp.cleanup()

    def test_chains_are_read_in_order_of_appearance(self):
        self.assertEqual(R.chains_in_pdb(self.pdb), ["A", "B"])

    def test_declared_residues_are_spread_across_the_chains_that_hold_them(self):
        """A paired antibody has two chains and the input column gives bare
        numbers. Putting them all on the first chain would drop the light
        chain's paratope, and HADDOCK3 would dock a half-restrained
        antibody without complaining."""
        spread = R._spread_across_chains([31, 50, 51], self.pdb, ["A", "B"])
        self.assertEqual(spread, {"A": [31], "B": [50, 51]})

    def test_residues_that_match_nothing_fall_back_rather_than_vanish(self):
        """Usually means the numbering differs. Losing the restraints
        entirely would turn information-driven docking into blind docking,
        which still produces output."""
        spread = R._spread_across_chains([900, 901], self.pdb, ["A", "B"])
        self.assertEqual(spread, {"A": [900, 901]})

    def test_the_antigen_chain_is_not_the_light_chain(self):
        """A paired antibody occupies A and B. Putting the antigen on B
        would make the restraints ambiguous, and HADDOCK3 resolves that
        ambiguity silently."""
        self.assertNotIn(R.ANTIGEN_CHAIN, ("A", "B"))


class CaseLookupTest(unittest.TestCase):
    def setUp(self):
        import csv
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.csv = self.work / "input.csv"
        with open(self.csv, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Ligand ID", "Target ID", "Epitope Residues"])
            writer.writerow(["AB1", "P1", "12-18"])

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_case_stem_finds_its_row(self):
        row = R.row_for_case("0_AB1_P1", self.csv)
        self.assertEqual(row["Epitope Residues"], "12-18")

    def test_an_unknown_case_is_bad_input_not_a_traceback(self):
        with self.assertRaises(R.CaseFailure) as caught:
            R.row_for_case("0_NOPE_P1", self.csv)
        self.assertEqual(caught.exception.reason, "BAD_INPUT")

    def test_a_stem_that_is_not_a_case_name_is_refused(self):
        with self.assertRaises(R.CaseFailure) as caught:
            R.row_for_case("not-a-case", self.csv)
        self.assertEqual(caught.exception.reason, "BAD_INPUT")


class ReasonCodeTest(unittest.TestCase):
    def test_every_reason_this_runner_emits_is_mapped(self):
        """`retry_policy.decide` raises on an unmapped code rather than
        guessing, so an unmapped reason stops Stage C for the whole run."""
        from ln3d_pipeline.config.retry_policy import REASON_DECISIONS

        for reason in (R.REASON_NO_STRUCTURE, R.REASON_NO_RESTRAINTS,
                       R.REASON_UNSUPPORTED, R.REASON_CNS, R.REASON_EXCEPTION,
                       "NO_OUTPUT", "BAD_INPUT", "DEFERRED_QUOTA"):
            with self.subTest(reason=reason):
                self.assertIn(reason, REASON_DECISIONS)


if __name__ == "__main__":
    unittest.main()
