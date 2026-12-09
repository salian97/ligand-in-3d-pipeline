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

    def test_the_two_molecules_get_different_chains(self):
        """HADDOCK3 gives one segment per input file, so the antibody is
        merged onto a single chain. The antigen must not share it: two
        molecules on one segment make every shared residue number a
        duplicate, and CNS aborts while reading coordinates."""
        self.assertNotEqual(R.ANTIBODY_CHAIN, R.ANTIGEN_CHAIN)

    def test_light_chain_residues_are_shifted_clear_of_the_heavy_chain(self):
        """Heavy runs to ~218 and light to ~214, so without a shift every
        light residue collides with a heavy one. The offset must exceed any
        plausible chain length."""
        self.assertGreater(R.LIGHT_CHAIN_OFFSET, 500)

    def test_the_shift_is_applied_per_chain_in_order(self):
        """The one arithmetic slip in this connector that is silent: a
        paratope residue written at the wrong number restrains a real
        residue that is not the one meant, and docking completes and scores
        normally."""
        moved = R.shift_residues({"A": [31, 52], "B": [50, 91]}, ["A", "B"])
        self.assertEqual(moved, [31, 52, 1050, 1091])

    def test_residues_on_an_unknown_chain_are_dropped_not_guessed(self):
        moved = R.shift_residues({"A": [31], "Z": [99]}, ["A", "B"])
        self.assertEqual(moved, [31])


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


HADDOCK3_VENV = Path(
    __import__("ln3d_pipeline.config.cluster_settings", fromlist=["x"]).HADDOCK3_VENV
).expanduser()
HAVE_PDBTOOLS = (HADDOCK3_VENV / "bin" / "pdb_chainxseg").is_file()


@unittest.skipUnless(HAVE_PDBTOOLS, "haddock3 virtualenv not installed")
class MoleculePreparationTest(unittest.TestCase):
    """The two bugs that cost two real docking runs.

    Neither is visible in the file on its own: the PDB and the restraints
    are each individually valid, and HADDOCK3 reports the consequence as a
    percentage of missing output rather than as anything naming the cause.
    """

    #: Two chains whose atom serial numbers restart mid-file, as a
    #: heavy+light antibody assembled from two sources does.
    #: Padded to 80 columns, as real PDB records are. pdb-tools index fixed
    #: columns directly, so a short line raises IndexError inside the tool
    #: rather than being treated as malformed -- which is itself worth
    #: knowing, and why this fixture is written the long way.
    RESTARTING_SERIALS = "\n".join(
        line.ljust(80) for line in (
            "ATOM      1  N   GLN A   1      43.176   5.183  38.366  1.00 23.92           N",
            "ATOM      2  CA  GLN A   1      44.074   6.277  38.812  1.00 23.47           C",
            "TER       3      GLN A   1",
            "ATOM      1  N   ASP B   1      13.176  15.183  18.366  1.00 23.92           N",
            "ATOM      2  CA  ASP B   1      14.074  16.277  18.812  1.00 23.47           C",
            "TER       3      ASP B   1",
            "END",
        )
    ) + "\n"

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.source = self.work / "in.pdb"
        self.source.write_text(self.RESTARTING_SERIALS)

    def tearDown(self):
        self._tmp.cleanup()

    def test_segment_ids_are_set(self):
        """Without these, every AIR restraint matches nothing, CNS makes
        zero models, and rigid-body fails at 100%."""
        out = R.prepare_molecule(self.source, self.work / "out.pdb")
        self.assertTrue(R.has_segids(out))
        line = next(l for l in out.read_text().splitlines() if l.startswith("ATOM"))
        self.assertEqual(line[21], line[72:76].strip(),
                         "segid must match the chain it was copied from")

    def test_atom_serials_are_renumbered_monotonically(self):
        """Restarting serials make preprocessing reject the file, and
        topology generation then yields one molecule out of two."""
        out = R.prepare_molecule(self.source, self.work / "out.pdb")
        serials = [int(l[6:11]) for l in out.read_text().splitlines()
                   if l.startswith("ATOM")]
        self.assertEqual(serials, sorted(serials))
        self.assertEqual(len(serials), len(set(serials)),
                         "duplicate serials are what broke topology")

    def test_renaming_a_chain_also_renames_its_segment(self):
        """The antigen is renamed to C. If the segid kept the old value the
        restraints would address a segment that no longer exists."""
        out = R.prepare_molecule(self.source, self.work / "out.pdb", chain="C")
        self.assertEqual(R.chains_in_pdb(out), ["C"])
        line = next(l for l in out.read_text().splitlines() if l.startswith("ATOM"))
        self.assertEqual(line[72:76].strip(), "C")

    def test_a_file_with_no_atoms_fails_rather_than_producing_an_empty_model(self):
        empty = self.work / "empty.pdb"
        empty.write_text("REMARK nothing here\nEND\n")
        with self.assertRaises(R.CaseFailure):
            R.prepare_molecule(empty, self.work / "out.pdb")


class ModelLookupTest(unittest.TestCase):
    """A ranked list and the models it names need not share a directory.

    A clustering module ranks models a refinement module wrote, and
    `clean = true` gzips module output. Searching only beside the list would
    make a perfectly good run report NO_OUTPUT.
    """

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.run = Path(self._tmp.name)
        self.emref = self.run / "4_emref"
        self.clust = self.run / "5_clustfcc"
        for d in (self.emref, self.clust):
            d.mkdir()
        self.clust.joinpath("clustfcc.tsv").write_text(
            "rank\tmodel_name\tscore\tcluster_id\n1\temref_3.pdb\t-28.4\t1\n"
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_model_in_a_previous_module_is_found(self):
        self.emref.joinpath("emref_3.pdb").write_text("ATOM\n")
        found = R.find_best_model(self.run)
        self.assertEqual(Path(found["structure_path"]).name, "emref_3.pdb")
        self.assertEqual(found["haddock_score"], -28.4)

    def test_a_compressed_model_is_found(self):
        """`clean = true` gzips module output, so the named file may not
        exist under exactly that name."""
        self.emref.joinpath("emref_3.pdb.gz").write_bytes(b"\x1f\x8b")
        found = R.find_best_model(self.run)
        self.assertTrue(Path(found["structure_path"]).name.startswith("emref_3.pdb"))

    def test_a_contact_companion_is_not_mistaken_for_the_model(self):
        """clustfcc writes <model>.con beside the models; returning that
        would hand downstream code a file with no coordinates."""
        self.emref.joinpath("emref_3.con").write_text("contacts\n")
        self.emref.joinpath("emref_3.pdb").write_text("ATOM\n")
        found = R.find_best_model(self.run)
        self.assertTrue(found["structure_path"].endswith(".pdb"))

    def test_a_genuinely_missing_model_is_still_a_failure(self):
        with self.assertRaises(R.CaseFailure) as caught:
            R.find_best_model(self.run)
        self.assertEqual(caught.exception.reason, "NO_OUTPUT")
