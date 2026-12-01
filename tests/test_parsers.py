"""
Tests for ln3d_pipeline.parsers: that every supported input format lands on
one canonical frame, and that a malformed database fails with an error that
says what is wrong.

Run from the repository root, inside this project's venv:

    python -m unittest tests.test_parsers -v
"""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import pandas as pd

from ln3d_pipeline.parsers import (
    PASSWORD_ENV,
    PASSWORD_FILE_ENV,
    InputFormatError,
    load_source,
    load_table,
)

try:
    import sqlalchemy  # noqa: F401
    HAS_SQLALCHEMY = True
except ImportError:  # the [mysql] extra is optional
    HAS_SQLALCHEMY = False

# One small database, written below into every supported format. Record 2 is
# deliberately ragged -- it is a protein ligand, so it has a sequence and no
# SMILES -- because JSON and XML order their columns by first appearance and
# that is exactly what the canonical ordering has to iron out.
RECORDS = [
    {
        "Ligand ID": "LIG001",
        "Ligand Name": "acetylsalicylic acid",
        "Ligand SMILES": "CC(=O)Oc1ccccc1C(=O)O",
        "Target ID": "P23219",
        "Target Sequence": "MLARALLLCAVLALSHTANPCCSHPCQNRGVCMSVGFDQYKCDCTRTGFYGENCSTPEFLT",
        "Source Database": "PubChem",
    },
    {
        "Ligand ID": "LIG002",
        "Ligand Name": "insulin A chain",
        "Ligand Type": "protein",
        "Ligand Sequence": "GIVEQCCTSICSLYQLENYCN",
        "Target ID": "P06213",
        "Target Sequence": "HLYPGEVCPGMDIRNNLTRLHELENCSVIEGHLQILLMFKTRPEDFRDLSFPKLIMITDYL",
        "Source Database": "UniProt",
    },
    {
        "Ligand ID": "LIG003",
        "Ligand Name": "heme",
        "Ligand CCD": "HEM",
        "Target ID": "P69905",
        "Target Sequence": "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKV",
        "Source Database": "PDB",
    },
]

#: XML tags cannot contain spaces, so this is how the same data is spelled there.
XML_HEADING = {key: key.replace(" ", "_") for record in RECORDS for key in record}


def write_all_formats(directory: Path) -> dict:
    """Write RECORDS into every supported format; return {suffix: path}."""
    frame = pd.DataFrame(RECORDS)
    paths = {}

    paths[".csv"] = directory / "db.csv"
    frame.to_csv(paths[".csv"], index=False)

    paths[".tsv"] = directory / "db.tsv"
    frame.to_csv(paths[".tsv"], sep="\t", index=False)

    paths[".xlsx"] = directory / "db.xlsx"
    frame.to_excel(paths[".xlsx"], index=False)

    paths[".json"] = directory / "db.json"
    paths[".json"].write_text(json.dumps({"records": RECORDS}, indent=2))

    root = ET.Element("database")
    for record in RECORDS:
        element = ET.SubElement(root, "record")
        for key, value in record.items():
            ET.SubElement(element, XML_HEADING[key]).text = value
    paths[".xml"] = directory / "db.xml"
    ET.ElementTree(root).write(paths[".xml"], encoding="utf-8", xml_declaration=True)

    return paths


def write_sqlite_database(directory: Path) -> tuple:
    """RECORDS in a SQLite table, with the DSN and query that read them back.

    SQLite rather than MySQL deliberately: SQLAlchemy sends both through the
    very same load_query path, so this covers the SQL reader with no server,
    no credentials and no network. Column names match RECORDS exactly, so any
    difference the test finds is the reader's, not a spelling artefact.
    """
    import sqlite3

    path = directory / "db.sqlite"
    columns = list(dict.fromkeys(key for record in RECORDS for key in record))
    quoted = ", ".join(f'"{column}"' for column in columns)
    placeholders = ", ".join("?" * len(columns))
    connection = sqlite3.connect(path)
    try:
        connection.execute(f"CREATE TABLE ligands ({quoted})")
        connection.executemany(
            f"INSERT INTO ligands ({quoted}) VALUES ({placeholders})",
            [[record.get(column) for column in columns] for record in RECORDS],
        )
        connection.commit()
    finally:
        connection.close()
    return f"sqlite:///{path}", f"SELECT {quoted} FROM ligands"


class ParserEquivalenceTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.paths = write_all_formats(self.work)

    def tearDown(self):
        self._tmp.cleanup()

    def test_every_format_produces_the_identical_canonical_frame(self):
        """The headline guarantee: the source format must not change the data."""
        frames = {suffix: load_table(path) for suffix, path in self.paths.items()}
        if HAS_SQLALCHEMY:
            dsn, query = write_sqlite_database(self.work)
            frames["sql"] = load_source(dsn, query=query)
        reference = frames[".csv"]

        self.assertEqual(len(reference), 3)
        for suffix, frame in frames.items():
            with self.subTest(format=suffix):
                pd.testing.assert_frame_equal(frame, reference)

    def test_columns_are_in_canonical_order_whatever_the_source_order(self):
        # Ligand Type and Ligand Sequence first appear in record 2, and
        # Ligand CCD only in record 3, so JSON and XML would otherwise order
        # them quite differently from the CSV.
        columns = list(load_table(self.paths[".xml"]).columns)
        self.assertEqual(
            columns[:4], ["Ligand ID", "Ligand Name", "Ligand Type", "Ligand SMILES"]
        )
        # Headings the schema does not know are kept, after the canonical ones.
        self.assertEqual(columns[-1], "Source Database")

    def test_a_ragged_record_leaves_empty_strings_not_nan(self):
        frame = load_table(self.paths[".json"])
        self.assertEqual(frame.loc[0, "Ligand Sequence"], "")
        self.assertEqual(frame.loc[1, "Ligand SMILES"], "")
        self.assertFalse(frame.isna().to_numpy().any())


class HeadingFoldingTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_legacy_and_separator_variant_headings_all_fold(self):
        path = self.work / "db.csv"
        path.write_text(
            "DrugBank ID,drug_smiles,UNIPROT-ID,Protein Sequence\n"
            "DB00001,CC(=O)O,P23219,MLARALLL\n"
        )
        frame = load_table(path)
        self.assertEqual(
            list(frame.columns),
            ["Ligand ID", "Ligand SMILES", "Target ID", "Target Sequence"],
        )
        self.assertEqual(frame.loc[0, "Ligand ID"], "DB00001")

    def test_nested_json_objects_flatten_onto_canonical_columns(self):
        path = self.work / "db.json"
        path.write_text(json.dumps([
            {
                "ligand": {"id": "LIG001", "smiles": "CC(=O)O"},
                "target": {"id": "P23219", "sequence": "MLARALLL"},
            }
        ]))
        # json_normalize produces "ligand.id", which folds to "Ligand ID"
        # because the schema ignores separators.
        frame = load_table(path)
        self.assertEqual(frame.loc[0, "Ligand ID"], "LIG001")
        self.assertEqual(frame.loc[0, "Target Sequence"], "MLARALLL")

    def test_identifiers_that_look_like_missing_values_are_kept(self):
        """`NA` is a real identifier and `01234` is not the number 1234."""
        path = self.work / "db.csv"
        path.write_text(
            "Ligand ID,Ligand SMILES,Target ID,Target Sequence\n"
            "01234,CC(=O)O,NA,MLARALLL\n"
        )
        frame = load_table(path)
        self.assertEqual(frame.loc[0, "Ligand ID"], "01234")
        self.assertEqual(frame.loc[0, "Target ID"], "NA")

    def test_surrounding_whitespace_is_stripped_but_case_is_not(self):
        path = self.work / "db.csv"
        path.write_text(
            "Ligand ID,Ligand SMILES,Target ID,Target Sequence\n"
            "  LIG001  ,  CC(=O)O ,P23219,  MLARallL \n"
        )
        frame = load_table(path)
        self.assertEqual(frame.loc[0, "Ligand ID"], "LIG001")
        self.assertEqual(frame.loc[0, "Ligand SMILES"], "CC(=O)O")
        self.assertEqual(frame.loc[0, "Target Sequence"], "MLARallL")


class ExtraHeadingTest(unittest.TestCase):
    """Headings the schema does not recognise are metadata, not errors."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_underscores_in_extra_headings_read_as_spaces(self):
        # XML tags cannot contain a space, so this is not a curator's choice.
        path = self.work / "db.csv"
        path.write_text(
            "Ligand ID,Ligand SMILES,Target ID,Target Sequence,Assay_Type,IC50\n"
            "LIG001,CC(=O)O,P23219,MLARALLL,binding,42\n"
        )
        frame = load_table(path)
        self.assertIn("Assay Type", frame.columns)
        # ...but case is left alone: an extra heading is presentation.
        self.assertIn("IC50", frame.columns)
        self.assertEqual(frame.loc[0, "Assay Type"], "binding")

    def test_extra_headings_that_collide_once_normalised_are_rejected(self):
        path = self.work / "db.csv"
        path.write_text(
            "Ligand ID,Ligand SMILES,Target ID,Target Sequence,Assay_Type,Assay Type\n"
            "LIG001,CC(=O)O,P23219,MLARALLL,binding,functional\n"
        )
        with self.assertRaises(InputFormatError) as caught:
            load_table(path)
        self.assertIn("Assay Type", str(caught.exception))


class MalformedInputTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_missing_required_columns_are_named_alongside_what_was_found(self):
        path = self.work / "db.csv"
        path.write_text("Ligand ID,Ligand SMILES\nLIG001,CC(=O)O\n")
        with self.assertRaises(InputFormatError) as caught:
            load_table(path)
        message = str(caught.exception)
        self.assertIn("Target ID", message)
        self.assertIn("Target Sequence", message)
        self.assertIn("Columns found", message)
        self.assertIn("Ligand SMILES", message)

    def test_declared_type_without_its_representation_column_is_rejected(self):
        path = self.work / "db.csv"
        path.write_text(
            "Ligand ID,Ligand Type,Ligand SMILES,Target ID,Target Sequence\n"
            "LIG001,protein,CC(=O)O,P23219,MLARALLL\n"
        )
        with self.assertRaises(InputFormatError) as caught:
            load_table(path)
        self.assertIn("Ligand Sequence", str(caught.exception))

    def test_unknown_ligand_type_is_rejected_with_the_valid_ones(self):
        path = self.work / "db.csv"
        path.write_text(
            "Ligand ID,Ligand Type,Ligand SMILES,Target ID,Target Sequence\n"
            "LIG001,peptoid,CC(=O)O,P23219,MLARALLL\n"
        )
        with self.assertRaises(InputFormatError) as caught:
            load_table(path)
        message = str(caught.exception)
        self.assertIn("peptoid", message)
        self.assertIn("small_molecule", message)

    def test_identifiers_that_cannot_round_trip_a_filename_are_rejected(self):
        """Case files are <n>_<ligand>_<target>.yaml, so an underscore in an
        identifier makes the name unparseable and the result unattributable."""
        path = self.work / "db.csv"
        path.write_text(
            "Ligand ID,Ligand SMILES,Target ID,Target Sequence\n"
            "LIG_001,CC(=O)O,P23219,MLARALLL\n"
            "LIG:002,CC(=O)O,P23219,MLARALLL\n"
        )
        with self.assertRaises(InputFormatError) as caught:
            load_table(path)
        message = str(caught.exception)
        self.assertIn("LIG_001", message)
        self.assertIn("LIG:002", message)

    def test_dots_and_hyphens_in_identifiers_are_allowed(self):
        path = self.work / "db.csv"
        path.write_text(
            "Ligand ID,Ligand SMILES,Target ID,Target Sequence\n"
            "CCD-HEM,CC(=O)O,P23219.2,MLARALLL\n"
        )
        self.assertEqual(load_table(path).loc[0, "Ligand ID"], "CCD-HEM")

    def test_unsupported_suffix_lists_what_is_supported(self):
        path = self.work / "db.parquet"
        path.write_bytes(b"not really a parquet file")
        with self.assertRaises(InputFormatError) as caught:
            load_table(path)
        message = str(caught.exception)
        self.assertIn(".parquet", message)
        self.assertIn(".xml", message)

    def test_ambiguous_json_says_which_lists_it_found(self):
        path = self.work / "db.json"
        path.write_text(json.dumps({"records": [{"a": 1}], "notes": ["x"]}))
        with self.assertRaises(InputFormatError) as caught:
            load_table(path)
        message = str(caught.exception)
        self.assertIn("records", message)
        self.assertIn("notes", message)

    def test_a_missing_file_is_a_file_not_found_not_a_format_error(self):
        with self.assertRaises(FileNotFoundError):
            load_table(self.work / "nope.csv")


class ShippedExamplesTest(unittest.TestCase):
    """The four example files are one database written four ways. Editing one
    and forgetting the others would make them quietly disagree, which is the
    opposite of what they are published to demonstrate."""

    EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "mini_databases"

    def test_the_shipped_examples_are_all_the_same_database(self):
        paths = sorted(self.EXAMPLES.glob("example_database.*"))
        self.assertEqual(
            [p.suffix for p in paths], [".csv", ".json", ".tsv", ".xml"],
            "an example format is missing",
        )
        frames = {p.suffix: load_table(p) for p in paths}
        reference = frames[".csv"]
        self.assertEqual(len(reference), 12)
        for suffix, frame in frames.items():
            with self.subTest(format=suffix):
                pd.testing.assert_frame_equal(frame, reference)

    def test_the_examples_cover_every_ligand_type(self):
        from ln3d_pipeline.schema import LigandType

        frame = load_table(self.EXAMPLES / "example_database.csv")
        self.assertEqual(
            set(frame["Ligand Type"]), {t.value for t in LigandType},
            "the examples should demonstrate every ligand type the schema supports",
        )


class StageAIntegrationTest(unittest.TestCase):
    """The parser is only useful if Stage A actually goes through it."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        import ln3d_pipeline.config.cluster_settings as cs
        self._cs = cs
        self._orig = (cs.STATE_DIR, cs.RUN_LEDGER_PATH, cs.MAX_PROTEIN_LENGTH)
        cs.STATE_DIR = self.work / "state"
        cs.RUN_LEDGER_PATH = cs.STATE_DIR / "run_ledger.csv"
        cs.MAX_PROTEIN_LENGTH = 500

    def tearDown(self):
        (self._cs.STATE_DIR, self._cs.RUN_LEDGER_PATH,
         self._cs.MAX_PROTEIN_LENGTH) = self._orig
        self._tmp.cleanup()

    def test_stage_a_accepts_an_xml_database_and_writes_a_canonical_input_csv(self):
        from ln3d_pipeline.generate_yamls import run as stage_a_run

        paths = write_all_formats(self.work)
        run_dir = self.work / "run-from-xml"
        stage_a_run(run_dir, paths[".xml"])

        written = pd.read_csv(run_dir / "input.csv", dtype=str, keep_default_na=False)
        self.assertEqual(list(written.columns)[0], "Ligand ID")
        self.assertIn("Source Database", written.columns)
        self.assertEqual(sorted(written["Ligand ID"]), ["LIG001", "LIG002", "LIG003"])


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAS_SQLALCHEMY, "the [mysql] extra is not installed")
class SqlSourceTest(unittest.TestCase):
    """Reading a database directly, exercised through SQLite."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self._saved_env = {
            key: os.environ.pop(key, None)
            for key in (PASSWORD_ENV, PASSWORD_FILE_ENV)
        }

    def tearDown(self):
        for key, value in self._saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._tmp.cleanup()

    def _table(self, create_sql: str, rows: list) -> str:
        import sqlite3

        path = self.work / "t.sqlite"
        connection = sqlite3.connect(path)
        try:
            connection.execute(create_sql)
            width = len(rows[0]) if rows else 0
            connection.executemany(
                f"INSERT INTO t VALUES ({', '.join('?' * width)})", rows
            )
            connection.commit()
        finally:
            connection.close()
        return f"sqlite:///{path}"

    def test_underscored_sql_aliases_fold_to_canonical_headings(self):
        """XML cannot carry a space in a tag and nor can an unquoted SQL
        alias, which is why extract_drugbank.sql aliases ligand_id and the
        rest. They must arrive as the canonical headings."""
        dsn = self._table(
            "CREATE TABLE t (ligand_id TEXT, ligand_smiles TEXT, "
            "target_id TEXT, target_sequence TEXT)",
            [("LIG001", "CCO", "P00001", "MKVLW")],
        )
        frame = load_source(dsn, query="SELECT * FROM t")
        self.assertEqual(
            list(frame.columns)[:4],
            ["Ligand ID", "Ligand SMILES", "Target ID", "Target Sequence"],
        )

    def test_a_numeric_column_is_not_turned_into_a_float(self):
        """The reason values are stringified by hand rather than by pandas:
        one NULL in an integer column makes the whole column float, and an
        id of 1234 comes back as '1234.0'."""
        dsn = self._table(
            "CREATE TABLE t (ligand_id INTEGER, target_id TEXT, "
            "target_sequence TEXT, batch INTEGER)",
            [(1234, "P00001", "MKVLW", 7), (5678, "P00002", "MKVLW", None)],
        )
        frame = load_source(dsn, query="SELECT * FROM t")
        self.assertEqual(list(frame["Ligand ID"]), ["1234", "5678"])
        self.assertEqual(list(frame["batch"]), ["7", ""],
                         "a NULL must become an empty string, not 'nan'")

    def test_null_becomes_an_empty_string_like_every_other_source(self):
        dsn = self._table(
            "CREATE TABLE t (ligand_id TEXT, ligand_smiles TEXT, "
            "target_id TEXT, target_sequence TEXT)",
            [("LIG001", None, "P00001", "MKVLW")],
        )
        frame = load_source(dsn, query="SELECT * FROM t")
        self.assertEqual(frame.loc[0, "Ligand SMILES"], "")
        self.assertFalse(frame.isna().to_numpy().any())

    def test_sql_input_is_validated_exactly_like_a_file(self):
        """A database is not a trusted source: the same schema rules apply."""
        dsn = self._table(
            "CREATE TABLE t (ligand_id TEXT, target_id TEXT)",
            [("LIG001", "P00001")],
        )
        with self.assertRaises(InputFormatError) as caught:
            load_source(dsn, query="SELECT * FROM t")
        self.assertIn("Target Sequence", str(caught.exception))

    def test_a_connection_string_without_a_query_is_refused(self):
        with self.assertRaises(InputFormatError) as caught:
            load_source("mysql+pymysql://user@host/db")
        self.assertIn("--sql-query", str(caught.exception))

    def test_a_file_with_a_query_is_refused(self):
        paths = write_all_formats(self.work)
        with self.assertRaises(InputFormatError) as caught:
            load_source(paths[".csv"], query="SELECT 1")
        self.assertIn("rather than a database", str(caught.exception))

    def test_a_world_readable_password_file_is_refused(self):
        """On a shared cluster a loose password file is a real exposure, so
        this fails rather than quietly using it."""
        secret = self.work / "db.pw"
        secret.write_text("hunter2\n")
        secret.chmod(0o644)
        os.environ[PASSWORD_FILE_ENV] = str(secret)

        dsn = self._table(
            "CREATE TABLE t (ligand_id TEXT, target_id TEXT, target_sequence TEXT)",
            [("LIG001", "P00001", "MKVLW")],
        )
        with self.assertRaises(InputFormatError) as caught:
            load_source(dsn, query="SELECT * FROM t")
        self.assertIn("chmod 600", str(caught.exception))

    def test_a_locked_down_password_file_is_accepted(self):
        """The companion to the refusal above: correct permissions pass, and a
        password that the engine has no use for is simply not applied."""
        secret = self.work / "db.pw"
        secret.write_text("hunter2\n")
        secret.chmod(0o600)
        os.environ[PASSWORD_FILE_ENV] = str(secret)

        dsn = self._table(
            "CREATE TABLE t (ligand_id TEXT, target_id TEXT, target_sequence TEXT)",
            [("LIG001", "P00001", "MKVLW")],
        )
        frame = load_source(dsn, query="SELECT * FROM t")
        self.assertEqual(list(frame["Ligand ID"]), ["LIG001"])
