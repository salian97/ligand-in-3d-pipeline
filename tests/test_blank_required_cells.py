"""A required column that is blank must drop its row, whatever pandas calls
the column's type.

`remove_invalid_rows` guarded its blank-string test with
`dtype == 'object'`. That was true under pandas 1 and 2, where a column of
text is an object column. Under pandas 3 the same column arrives as
`StringDtype`, the guard is false, the string test never runs, and only an
*absent* cell is caught. A cell containing spaces is not absent.

What escapes then is not harmless. A blank target id becomes part of a case
filename, so the case is written somewhere unparseable; a blank sequence
reaches the YAML generator, which stops Stage A without naming the row that
caused it. Both are silent until the run is already going.

The tests below assert behaviour, never a dtype, so they keep meaning
whatever a future pandas decides to call a column of text.
"""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline.framework.data_processor import DataProcessor


class BlankRequiredCellTest(unittest.TestCase):

    def process(self, rows, columns=("Target ID", "Target Sequence")):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.csv"
            with path.open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["Target ID", "Target Sequence"])
                w.writerows(rows)
            dp = DataProcessor(str(path), list(columns))
            dp.remove_invalid_rows(list(columns))
            kept = [tuple(r) for r in dp.df.astype(str).values.tolist()]
            return kept, dp.dropped_log

    def test_a_whitespace_only_cell_is_blank(self):
        """The case the dtype guard let through."""
        kept, dropped = self.process([["P1", "MKT"], ["   ", "MKT"]])
        self.assertEqual(len(kept), 1, f"a spaces-only id survived: {kept}")
        self.assertEqual(len(dropped), 1)

    def test_an_empty_cell_is_blank(self):
        kept, _ = self.process([["P1", "MKT"], ["", "MKT"]])
        self.assertEqual(len(kept), 1)

    def test_a_tab_only_cell_is_blank(self):
        kept, _ = self.process([["P1", "MKT"], ["\t", "MKT"]])
        self.assertEqual(len(kept), 1, "a tab-only id survived")

    def test_every_dropped_row_is_accounted_for(self):
        """Silent dropping is the defect this method exists to prevent, so a
        row removed here must say which column removed it."""
        _, dropped = self.process([["P1", "MKT"], ["  ", "MKT"], ["P3", "  "]])
        self.assertEqual(len(dropped), 2)
        columns = {d["column"] for d in dropped}
        self.assertEqual(columns, {"Target ID", "Target Sequence"})
        for d in dropped:
            self.assertIn("empty", d["reason"])

    def test_a_row_with_content_is_kept(self):
        """The filter must not become so wide it eats real rows -- a value
        that merely has surrounding spaces is a value."""
        kept, dropped = self.process([["P1", "MKT"], ["  P2  ", "MKT"]])
        self.assertEqual(len(kept), 2, f"a padded but real id was dropped: {dropped}")

    def test_a_zero_is_not_blank(self):
        """`0` is falsey in Python and a perfectly good identifier."""
        kept, _ = self.process([["0", "MKT"]])
        self.assertEqual(len(kept), 1, "the identifier '0' was treated as blank")


if __name__ == "__main__":
    unittest.main()
