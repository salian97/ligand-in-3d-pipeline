"""Two headings that mean the same column must be refused, not merged.

Heading folding is deliberately forgiving: `Ligand ID`, `ligand_id` and
`Ligand-ID` all mean the same thing, which is what lets a database written by
someone else be read without editing it first. The cost is that two *different*
headings in one file can fold to one canonical name.

Renaming both then produces a frame with two columns of the same name. pandas
permits that, so nothing raises; but `frame["Ligand ID"]` stops being a column
and becomes a two-column frame, and from there what happens depends on which
piece of code touches it first. The observed symptom was an error claiming the
*heading* was an invalid identifier value -- true in its own terms, and
impossible to act on.

There is no right answer to pick between the two columns, so this does not try.
It refuses the file and says which headings collided.
"""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline.parsers import InputFormatError, load_table
from ln3d_pipeline.schema import canonicalize_headings

SEQ = "MKTAYIAKQRQISFVKSHFSRQ"


class CanonicaliseHeadingsTest(unittest.TestCase):

    def test_distinct_headings_still_map(self):
        mapping = canonicalize_headings(
            ["Ligand ID", "Target ID", "Target Sequence"])
        self.assertEqual(mapping["Ligand ID"], "Ligand ID")
        self.assertEqual(mapping["Target Sequence"], "Target Sequence")

    def test_unrecognised_headings_are_left_alone(self):
        """Extra metadata is passed through untouched, so it must not be
        mistaken for a collision."""
        mapping = canonicalize_headings(["Ligand ID", "Notes", "Assay"])
        self.assertNotIn("Notes", mapping)
        self.assertNotIn("Assay", mapping)

    def test_two_spellings_of_one_column_are_refused(self):
        with self.assertRaises(ValueError) as caught:
            canonicalize_headings(["Ligand ID", "ligand_id", "Target ID"])
        message = str(caught.exception)
        self.assertIn("Ligand ID", message)
        self.assertIn("ligand_id", message)

    def test_the_same_heading_twice_is_also_refused(self):
        with self.assertRaises(ValueError):
            canonicalize_headings(["Ligand ID", "Ligand ID"])

    def test_a_collision_elsewhere_is_still_caught(self):
        with self.assertRaises(ValueError) as caught:
            canonicalize_headings(["Target Sequence", "target-sequence"])
        self.assertIn("Target Sequence", str(caught.exception))


class CollidingHeadingsInAFileTest(unittest.TestCase):

    def write(self, header, row):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "db.csv"
        with path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerow(row)
        return path

    def test_the_file_is_refused_with_a_message_that_can_be_acted_on(self):
        path = self.write(
            ["Ligand ID", "ligand_id", "Target ID", "Target Sequence"],
            ["DB1", "DB_OTHER", "P1", SEQ])
        with self.assertRaises(InputFormatError) as caught:
            load_table(path)
        message = str(caught.exception)
        self.assertIn("ligand_id", message,
                      "the message must name the colliding heading")
        self.assertIn("Ligand ID", message)
        self.assertNotIn("may only contain letters", message,
                         "the old, misleading diagnosis must not resurface")

    def test_a_normal_file_still_loads(self):
        path = self.write(["Ligand ID", "Target ID", "Target Sequence"],
                          ["DB1", "P1", SEQ])
        frame = load_table(path)
        self.assertEqual(len(frame), 1)
        self.assertEqual(str(frame["Ligand ID"].tolist()[0]), "DB1")

    def test_a_file_with_extra_columns_still_loads(self):
        path = self.write(
            ["Ligand ID", "Target ID", "Target Sequence", "Assay", "Notes"],
            ["DB1", "P1", SEQ, "x", "y"])
        frame = load_table(path)
        self.assertEqual(len(frame), 1)


class CollidingHeadingsInARegistryTest(unittest.TestCase):
    """The other caller of `canonicalize_headings`.

    A run ledger is read with the same folding, so the same collision can
    happen there -- a legacy file carrying `DrugBank ID` alongside a
    canonical `Ligand ID`, say. Refusing is right: a ledger decides which
    pairs a run skips as already settled, so picking a column at random
    would silently change what gets recomputed. But the refusal has to name
    the file, because a path is all that identifies a registry.
    """

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, header, row):
        path = self.work / "run_ledger.csv"
        with open(path, "w", newline="") as f:
            csv.writer(f).writerows([header, row])
        return path

    def test_a_colliding_registry_is_refused_by_name(self):
        from ln3d_pipeline.run_ledger import PairRegistry

        path = self.write(
            ["pair_key", "DrugBank ID", "Ligand ID", "Target ID", "status"],
            ["DB1_P1", "DB1", "DB1", "P1", "SUCCESS"])
        with self.assertRaises(ValueError) as caught:
            PairRegistry(path, ["status"])
        message = str(caught.exception)
        self.assertIn(str(path), message, "the refusal must name the file")
        self.assertIn("same column", message, "and say what is wrong with it")

    def test_a_legacy_registry_still_folds(self):
        """The reason the folding is there at all: an older file spelling
        the columns the DrugBank way must keep loading."""
        from ln3d_pipeline.run_ledger import PairRegistry

        path = self.write(
            ["pair_key", "DrugBank ID", "UniProt ID", "status"],
            ["DB1_P1", "DB1", "P1", "SUCCESS"])
        registry = PairRegistry(path, ["status"])
        self.assertEqual(registry.get("DB1", "P1")["Ligand ID"], "DB1")


if __name__ == "__main__":
    unittest.main()
