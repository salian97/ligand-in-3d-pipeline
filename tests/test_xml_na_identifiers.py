"""An identifier spelled like a missing value must survive XML.

`NA`, `NULL`, `None`, `N/A` and `nan` are all real text. pandas treats them as
missing by default, which is why every other reader in this module passes
`keep_default_na=False`. `read_xml` does not accept that argument -- not in
pandas 3, which is what this project runs -- so the XML path had no way to
say it, and silently turned those identifiers into NaN.

The consequence is not a crash. The row survives with an empty identifier,
and an empty identifier becomes part of a case filename, so the same database
read as CSV and as XML produces different cases. One of them is wrong and
nothing says which.

These tests are about *values*, never about which library parses the file, so
they stay meaningful if the reader is replaced again.
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ln3d_pipeline.parsers import InputFormatError, load_table

#: Spellings pandas would otherwise swallow, restricted to those that are
#: legal identifiers here. `N/A` is deliberately not in the list: it is
#: rejected for containing a slash, which is a different and correct rule --
#: see test_a_slash_is_refused_for_the_right_reason.
NA_LIKE = ["NA", "NULL", "None", "nan", "NaN", "null", "none", "-"]


class XmlNaLikeIdentifierTest(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write_xml(self, rows):
        path = self.work / "db.xml"
        body = "".join(
            "<record>"
            + "".join(f"<{k}>{v}</{k}>" for k, v in row.items())
            + "</record>"
            for row in rows
        )
        path.write_text(f"<database>{body}</database>")
        return path

    def test_na_like_identifiers_survive(self):
        rows = [{"Ligand_ID": v, "Target_ID": "P1", "Target_Sequence": "MKT"}
                for v in NA_LIKE]
        frame = load_table(self.write_xml(rows))
        got = [str(v) for v in frame[frame.columns[0]].tolist()]
        self.assertEqual(
            got, NA_LIKE,
            "identifiers that merely look like missing values were destroyed",
        )

    def test_nothing_in_an_xml_database_reads_back_as_nan(self):
        rows = [{"Ligand_ID": v, "Target_ID": "P1", "Target_Sequence": "MKT"}
                for v in NA_LIKE]
        frame = load_table(self.write_xml(rows))
        self.assertFalse(
            frame.isna().any().any(),
            f"NaN appeared in a file that contains none:\n{frame}",
        )

    def test_an_absent_element_is_empty_not_missing(self):
        """A record that omits a field entirely is a different thing from one
        that spells it `NA`, and both must be representable."""
        path = self.write_xml([
            {"Ligand_ID": "DB1", "Target_ID": "P1",
             "Target_Sequence": "MKT", "Note": "x"},
            {"Ligand_ID": "DB2", "Target_ID": "P2", "Target_Sequence": "MKT"},
        ])
        frame = load_table(path)
        self.assertFalse(frame.isna().any().any())
        self.assertEqual(str(frame["Note"].tolist()[1]), "")

    def test_an_empty_element_stays_empty(self):
        path = self.write_xml([{"Ligand_ID": "DB1", "Target_ID": "",
                                "Target_Sequence": "MKT"}])
        frame = load_table(path)
        self.assertEqual(str(frame["Target ID"].tolist()[0]), "")

    def test_xml_agrees_with_csv_on_the_same_records(self):
        """The point of the defect: two spellings of one database must not
        disagree."""
        rows = [{"Ligand_ID": "NA", "Target_ID": "NULL", "Target_Sequence": "MKT"},
                {"Ligand_ID": "DB1", "Target_ID": "P1", "Target_Sequence": "MKT"}]
        xml = load_table(self.write_xml(rows))

        csv_path = self.work / "db.csv"
        csv_path.write_text(
            "Ligand ID,Target ID,Target Sequence\nNA,NULL,MKT\nDB1,P1,MKT\n")
        csv = load_table(csv_path)

        self.assertEqual(
            [list(map(str, r)) for r in xml.values.tolist()],
            [list(map(str, r)) for r in csv.values.tolist()],
            "the same database read as XML and as CSV disagreed",
        )

    def test_a_slash_is_refused_for_the_right_reason(self):
        """`N/A` must not be silently nulled -- but it must still be refused,
        because an identifier becomes part of a case filename. The point is
        that the refusal is explicit and says why."""
        path = self.write_xml([{"Ligand_ID": "N/A", "Target_ID": "P1",
                                "Target_Sequence": "MKT"}])
        with self.assertRaises(InputFormatError) as caught:
            load_table(path)
        message = str(caught.exception)
        self.assertIn("N/A", message, "the refusal must quote the value")
        self.assertIn("filename", message,
                      "the refusal must say why, not merely that")

    def test_a_malformed_file_is_still_a_format_error(self):
        """The rewrite must not lose the diagnosis that was there before."""
        path = self.work / "db.xml"
        path.write_text("<database><record><a>1</a>")
        with self.assertRaises(InputFormatError) as caught:
            load_table(path)
        self.assertIn("XML", str(caught.exception))

    def test_a_file_with_no_records_is_a_format_error(self):
        path = self.work / "db.xml"
        path.write_text("<database></database>")
        with self.assertRaises(InputFormatError):
            load_table(path)


class XmlShapeTest(unittest.TestCase):
    """Shapes `pd.read_xml` used to absorb, which a hand-written walk has to
    keep deliberately.

    Reading a database written by somebody else, without editing it first, is
    what this reader is for, so what counts is the shapes such a file arrives
    in -- not the subset the shipped example happens to use. Both of these
    were read correctly before the reader was replaced.
    """

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, text):
        path = self.work / "db.xml"
        path.write_text(text)
        return path

    def test_a_default_namespace_does_not_hide_every_heading(self):
        """Almost any schema-governed export carries one. ElementTree reports
        a namespaced tag as `{uri}Ligand_ID`, which matches no heading, so the
        whole file read as a table of unrecognised columns."""
        path = self.write(
            '<database xmlns="http://example.org/ln3dp"><record>'
            "<Ligand_ID>DB1</Ligand_ID><Target_ID>P1</Target_ID>"
            "<Target_Sequence>MKT</Target_Sequence>"
            "</record></database>"
        )
        frame = load_table(path)
        self.assertEqual(frame["Ligand ID"].tolist(), ["DB1"])
        self.assertEqual(frame["Target ID"].tolist(), ["P1"])

    def test_a_prefixed_namespace_is_handled_the_same_way(self):
        path = self.write(
            '<db:database xmlns:db="http://example.org/ln3dp"><db:record>'
            "<db:Ligand_ID>DB1</db:Ligand_ID><db:Target_ID>P1</db:Target_ID>"
            "<db:Target_Sequence>MKT</db:Target_Sequence>"
            "</db:record></db:database>"
        )
        self.assertEqual(load_table(path)["Ligand ID"].tolist(), ["DB1"])

    def test_fields_written_as_attributes_are_read(self):
        """A perfectly ordinary way to write a record, and one the previous
        reader accepted."""
        path = self.write(
            '<database><record Ligand_ID="DB1" Target_ID="P1" '
            'Target_Sequence="MKT"/></database>'
        )
        frame = load_table(path)
        self.assertEqual(frame["Ligand ID"].tolist(), ["DB1"])
        self.assertEqual(frame["Target Sequence"].tolist(), ["MKT"])

    def test_attributes_and_elements_in_one_record(self):
        path = self.write(
            '<database><record Ligand_ID="DB1">'
            "<Target_ID>P1</Target_ID><Target_Sequence>MKT</Target_Sequence>"
            "</record></database>"
        )
        frame = load_table(path)
        self.assertEqual(frame["Ligand ID"].tolist(), ["DB1"])
        self.assertEqual(frame["Target ID"].tolist(), ["P1"])

    def test_an_element_wins_over_an_attribute_of_the_same_name(self):
        """Nothing sensible writes both. The error message asks for elements,
        so elements are what is believed."""
        path = self.write(
            '<database><record Ligand_ID="ATTRIB">'
            "<Ligand_ID>ELEM</Ligand_ID><Target_ID>P1</Target_ID>"
            "<Target_Sequence>MKT</Target_Sequence>"
            "</record></database>"
        )
        self.assertEqual(load_table(path)["Ligand ID"].tolist(), ["ELEM"])

    def test_a_namespaced_identifier_still_keeps_its_na_spelling(self):
        """The two fixes must hold at once: the namespace is dropped from the
        heading, and `NA` in the value is left alone."""
        path = self.write(
            '<database xmlns="http://example.org/ln3dp"><record>'
            "<Ligand_ID>NA</Ligand_ID><Target_ID>P1</Target_ID>"
            "<Target_Sequence>MKT</Target_Sequence>"
            "</record></database>"
        )
        frame = load_table(path)
        self.assertEqual(frame["Ligand ID"].tolist(), ["NA"])
        self.assertFalse(frame.isna().any().any())


if __name__ == "__main__":
    unittest.main()
