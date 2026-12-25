"""
Multi-format input loading: CSV, TSV, JSON, XML, Excel and SQL to one
canonical DataFrame.

The pipeline accepts a ligand/target database in whichever format its source
exports. `load_source` is the single door they all come through: it reads a
file by suffix or runs a query against a database, folds the headings to the
canonical schema, and returns a frame that is identical no matter where it
came from. Every stage downstream reads that one shape and needs to know
nothing about the original source.

The shared half of that is `_canonicalise`, and it is deliberately the only
implementation: a MySQL query and a CSV of the same records are
indistinguishable downstream because they are put through literally the same
steps, not through two paths kept in step by hand.

Two deliberate choices in how values are read:

- **Everything is text.** No type inference, and no NA-sniffing. A target
  identifier of `NA` is a real identifier, not a missing value, and pandas'
  defaults would turn it into one; the same defaults turn an id of `01234`
  into the number 1234. Every consumer downstream treats these fields as
  strings, so they are read as strings and empty cells become `""`.
- **Headings fold, values do not.** `Ligand ID`, `ligand_id`, `LIGAND-ID`
  and JSON's nested `ligand.id` are one column, because the schema's folding
  ignores case and separators. Values are only stripped of surrounding
  whitespace, never case-folded -- sequences and SMILES are case-sensitive.

Unrecognised headings are passed through, so a source database's own metadata
survives into the results. They are normalised only where the file format left
the curator no choice: XML tags cannot contain a space, so `Source_Database`
and `Source Database` are the same heading and both arrive as the latter.
Case is preserved, because an unrecognised heading is presentation -- `IC50`
should not come back as `ic50`.
"""

import json
import os
import re
import sys
from pathlib import Path
from xml.etree import ElementTree
from typing import List, Optional

import pandas as pd

from ln3d_pipeline.schema import (
    CANONICAL_COLUMNS,
    ID_FORBIDDEN_RE,
    LIGAND_ID_COLUMN,
    LIGAND_REPRESENTATION_COLUMNS,
    LIGAND_TYPE_COLUMN,
    REQUIRED_COLUMNS,
    TARGET_ID_COLUMN,
    LigandType,
    canonicalize_headings,
    fold_heading,
)


class InputFormatError(ValueError):
    """The input file cannot be read as a ligand/target database.

    A ValueError subclass so existing `except ValueError` handlers still
    catch it, but distinguishable for callers that want to tell a malformed
    input apart from a genuine bug.
    """


#: Suffix -> reader name, lowercase. Also the list shown in error messages,
#: so adding a format here documents it everywhere.
SUPPORTED_SUFFIXES = {
    ".csv": "comma-separated",
    ".tsv": "tab-separated",
    ".tab": "tab-separated",
    ".json": "JSON records",
    ".xml": "XML records",
    ".xlsx": "Excel",
    ".xlsm": "Excel",
}


def _read_delimited(path: Path, separator: str) -> pd.DataFrame:
    return pd.read_csv(path, sep=separator, dtype=str, keep_default_na=False)


def _read_excel(path: Path) -> pd.DataFrame:
    return pd.read_excel(path, dtype=str, keep_default_na=False)


def _read_json(path: Path) -> pd.DataFrame:
    """
    Read a JSON database: either a top-level list of record objects, or an
    object wrapping exactly one such list (`{"records": [...]}`).

    Nested objects are flattened by json_normalize into dotted headings, and
    because the schema folds separators away, `{"ligand": {"id": "..."}}`
    lands in `Ligand ID` with no special handling.
    """
    try:
        with open(path) as handle:
            payload = json.load(handle)
    except json.JSONDecodeError as error:
        raise InputFormatError(f"{path} is not valid JSON: {error}") from error

    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        list_keys = [key for key, value in payload.items() if isinstance(value, list)]
        if len(list_keys) == 1:
            records = payload[list_keys[0]]
        elif not list_keys:
            raise InputFormatError(
                f"{path} contains a JSON object with no list of records. Expected "
                f'either a top-level list, or an object wrapping one, e.g. {{"records": [...]}}. '
                f"Found keys: {sorted(payload)[:8]}."
            )
        else:
            raise InputFormatError(
                f"{path} contains several lists ({sorted(list_keys)}), so which one holds "
                f"the records is ambiguous. Use a top-level list, or keep exactly one list "
                f'in the object, e.g. {{"records": [...]}}.'
            )
    else:
        raise InputFormatError(
            f"{path} must contain a list of records or an object wrapping one, "
            f"not a bare {type(payload).__name__}."
        )

    if not records:
        raise InputFormatError(f"{path} contains no records.")
    if not all(isinstance(record, dict) for record in records):
        raise InputFormatError(
            f"{path} must contain a list of JSON objects, one per ligand/target pair; "
            f"at least one entry is not an object."
        )
    return pd.json_normalize(records)


def _local_name(tag: str) -> str:
    """`{http://example.org/ns}Ligand_ID` -> `Ligand_ID`.

    ElementTree reports a namespaced tag in Clark notation, prefix expanded
    to the full URI. The URI identifies the vocabulary, not the field, and
    this project matches on the field, so it is dropped. Which namespace a
    heading came from is not recorded: two of them carrying the same local
    name in one record would be a genuine ambiguity, but it is not a shape
    anything here has met, and the file's own author would have to answer
    for it.
    """
    return tag.rpartition("}")[2] if tag.startswith("{") else tag


def _read_xml(path: Path) -> pd.DataFrame:
    """
    Read an XML database shaped as one element per record:

        <database>
          <record><Ligand_ID>...</Ligand_ID> ... </record>
          <record>...</record>
        </database>

    The element names are free -- only the nesting matters. XML tags cannot
    contain spaces, so `Ligand_ID` is the natural spelling and the schema's
    folding maps it to `Ligand ID`.

    Parsed with Python's own ElementTree rather than lxml: it is in the
    standard library, so the pipeline gains no dependency, and it does not
    resolve external entities, so a hostile input file cannot make the
    parser read other files off the machine.

    The elements are walked here rather than handed to `pd.read_xml` because
    of what that function does to text. Every other reader in this module
    passes `keep_default_na=False`, so that an identifier spelled `NA`,
    `NULL` or `None` stays the string somebody wrote. `read_xml` has no such
    argument -- not in pandas 3, which is what this project runs -- so there
    was no way to ask, and those identifiers silently became NaN. The row
    then survived with an empty id, which goes on to form part of a case
    filename, so one database read as CSV and as XML produced different
    cases with nothing to say which was right.

    Walking the tree keeps every value exactly as written. A field a record
    omits becomes an empty string, which is the same answer the other
    readers give, and is deliberately distinct from NaN.

    Two shapes `pd.read_xml` accepted have to be kept by hand, because a file
    written by someone else is the whole point and neither shape is exotic.
    A namespace, which almost any schema-governed export carries, makes
    ElementTree report every tag as `{uri}Ligand_ID`, matching no heading; the
    local name is taken instead. Fields written as attributes of the record
    rather than as child elements are read too, with a child element winning
    if a record somehow gives both, since that is the shape the error message
    above asks for.
    """
    try:
        root = ElementTree.parse(path).getroot()
    except ElementTree.ParseError as error:
        raise InputFormatError(
            f"{path} could not be read as XML records: {error}\n"
            f"  Expected one element per ligand/target pair, each wrapping the "
            f"field elements, inside a single root element."
        ) from error

    records = []
    for record in root:
        row = {_local_name(name): value for name, value in record.attrib.items()}
        for field in record:
            row[_local_name(field.tag)] = field.text if field.text is not None else ""
        if row:
            records.append(row)

    if not records:
        raise InputFormatError(
            f"{path} could not be read as XML records: no record elements "
            f"with fields were found.\n"
            f"  Expected one element per ligand/target pair, each wrapping the "
            f"field elements, inside a single root element."
        )

    # fillna covers a field some records carry and others omit; every value
    # that was present is already a string and is left untouched.
    return pd.DataFrame(records, dtype=str).fillna("")


def _read_by_suffix(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in (".csv",):
        return _read_delimited(path, ",")
    if suffix in (".tsv", ".tab"):
        return _read_delimited(path, "\t")
    if suffix in (".xlsx", ".xlsm"):
        return _read_excel(path)
    if suffix == ".json":
        return _read_json(path)
    if suffix == ".xml":
        return _read_xml(path)
    raise InputFormatError(
        f"Unsupported input format '{suffix or path.name}'. Supported: "
        + ", ".join(f"{s} ({what})" for s, what in sorted(SUPPORTED_SUFFIXES.items()))
        + ".\n  A database can also be read directly: pass a connection string such "
        "as 'mysql+pymysql://user@host/dbname' together with --sql-query. See "
        "examples/sql/ for a template query."
    )


def present_heading(name: str) -> str:
    """The display form of a heading the schema does not recognise.

    Underscores become spaces and runs of whitespace collapse, so that the
    same metadata column arrives under the same name whether it was read from
    a CSV (which allows spaces) or an XML file (whose tags cannot).
    """
    return re.sub(r"\s+", " ", str(name).replace("_", " ")).strip()


def _rename_extras(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Normalise the headings canonicalize_headings did not claim."""
    canonical = set(CANONICAL_COLUMNS)
    renames = {
        column: present_heading(column)
        for column in frame.columns
        if column not in canonical and present_heading(column) != column
    }
    if not renames:
        return frame

    renamed = frame.rename(columns=renames)
    duplicates = sorted({c for c in renamed.columns if list(renamed.columns).count(c) > 1})
    if duplicates:
        raise InputFormatError(
            f"{path} has headings that collide once underscores are read as spaces: "
            f"{', '.join(duplicates)}. Rename one of each pair -- keeping both would "
            f"silently drop a column."
        )
    return renamed


def _normalise_values(frame: pd.DataFrame) -> pd.DataFrame:
    """Every cell to a stripped string, missing values to ''."""
    frame = frame.astype(object).where(frame.notna(), "")
    for column in frame.columns:
        frame[column] = frame[column].map(lambda value: str(value).strip())
    return frame


def order_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Canonical columns first in schema order, then the source's own extras.

    Formats disagree about column order -- XML and JSON order by first
    appearance, so a field only used by later records lands at the end. Fixing
    the order here is what makes the same database produce a byte-identical
    `input.csv` whichever format it was read from.
    """
    canonical = [c for c in CANONICAL_COLUMNS if c in frame.columns]
    extras = [c for c in frame.columns if c not in canonical]
    return frame[canonical + extras]


def _validate(frame: pd.DataFrame, path: Path) -> None:
    problems: List[str] = []

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        problems.append(f"missing required column(s): {', '.join(missing)}")

    # If the file declares ligand types, the columns those types are
    # represented by have to exist. Checked per declared type rather than per
    # row: a row with an empty SMILES is a filtering decision (see
    # filtering.py), but a file of proteins with no Ligand Sequence column at
    # all is a malformed input and should fail now, not 4,000 rows later.
    if LIGAND_TYPE_COLUMN in frame.columns:
        declared = {value for value in frame[LIGAND_TYPE_COLUMN] if value}
        for value in sorted(declared):
            folded = fold_heading(value)
            match = next((t for t in LigandType if fold_heading(t.value) == folded), None)
            if match is None:
                problems.append(
                    f"unknown {LIGAND_TYPE_COLUMN} {value!r}; expected one of "
                    f"{', '.join(t.value for t in LigandType)}"
                )
                continue
            needed = LIGAND_REPRESENTATION_COLUMNS[match]
            if not any(column in frame.columns for column in needed):
                problems.append(
                    f"{LIGAND_TYPE_COLUMN} {match.value!r} is used, but none of its "
                    f"representation columns are present: {', '.join(needed)}"
                )

    # Every case is written to disk as <n>_<ligand>_<target>[_P].yaml and read
    # back by schema.parse_case_stem, so an identifier containing an
    # underscore -- the separator -- or anything else outside [A-Za-z0-9.-]
    # produces a filename that cannot be parsed back into its pair. Caught
    # here, at the only door into the pipeline, rather than thousands of
    # unattributable results later.
    for column in (LIGAND_ID_COLUMN, TARGET_ID_COLUMN):
        if column not in frame.columns:
            continue
        offenders = sorted({v for v in frame[column] if v and ID_FORBIDDEN_RE.search(v)})
        if offenders:
            shown = ", ".join(repr(v) for v in offenders[:5])
            more = f" (and {len(offenders) - 5} more)" if len(offenders) > 5 else ""
            problems.append(
                f"{column} may only contain letters, digits, '.' and '-', because it "
                f"becomes part of a case filename. Rejected: {shown}{more}"
            )

    if problems:
        raise InputFormatError(
            f"{path} is not a usable ligand/target database:\n"
            + "".join(f"  - {problem}\n" for problem in problems)
            + f"  Columns found: {list(frame.columns)}"
        )


def _canonicalise(frame: pd.DataFrame, source) -> pd.DataFrame:
    """The steps every source shares, in the order that makes all of them
    produce one identical frame.

    `source` is only ever used to say where a problem came from, so a
    redacted connection string is as acceptable here as a path.
    """
    # canonicalize_headings refuses a file where two headings fold to one
    # column. It cannot name the file, so it raises a plain ValueError and
    # the source is attached here.
    try:
        renames = canonicalize_headings(frame.columns)
    except ValueError as error:
        raise InputFormatError(
            f"{source} is not a usable ligand/target database:\n  - {error}"
        ) from error
    frame = frame.rename(columns=renames)
    frame = _rename_extras(frame, source)
    frame = _normalise_values(frame)
    frame = order_columns(frame)
    _validate(frame, source)
    return frame


def load_table(path) -> pd.DataFrame:
    """
    Read a ligand/target database file in any supported format into one
    canonical DataFrame, or raise InputFormatError explaining why it cannot be.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input database not found: {path}")
    return _canonicalise(_read_by_suffix(path), path)


#: A source given as a database URL rather than a file path, e.g.
#: "mysql+pymysql://curator@db.example.org/drugbank". This is tested on the
#: raw string, before the filesystem is consulted, because a URL is not a
#: path: pathlib collapses the "//" and would silently turn the example above
#: into "mysql+pymysql:/curator@db.example.org/drugbank".
_DSN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*://")

#: Where a database password may come from. Never the connection string: on a
#: shared cluster a command line is visible to every other user through `ps`,
#: and it is written to the shell history besides.
PASSWORD_ENV = "LN3DP_DB_PASSWORD"
PASSWORD_FILE_ENV = "LN3DP_DB_PASSWORD_FILE"


def looks_like_dsn(source) -> bool:
    """Whether this source names a database rather than a file."""
    return bool(_DSN_RE.match(str(source)))


def redact(dsn) -> str:
    """A connection string safe to put in an error message or a log line."""
    return re.sub(r"://([^:/@]*):[^@]*@", r"://\1:***@", str(dsn))


def _password_from_environment() -> Optional[str]:
    path = os.environ.get(PASSWORD_FILE_ENV)
    if path:
        file = Path(path).expanduser()
        try:
            mode = file.stat().st_mode
        except OSError as exc:
            raise InputFormatError(
                f"{PASSWORD_FILE_ENV} names {file}, which cannot be read: {exc}"
            ) from exc
        if mode & 0o077:
            raise InputFormatError(
                f"{file} is readable by other users on this shared system "
                f"(mode {oct(mode & 0o777)}). Fix it with:  chmod 600 {file}"
            )
        return file.read_text().strip()
    return os.environ.get(PASSWORD_ENV) or None


def _connection_url(dsn: str):
    """Resolve the connection string into a URL carrying its password."""
    from sqlalchemy.engine import make_url

    url = make_url(dsn)
    if url.password:
        sys.stderr.write(
            "ln3d_pipeline.parsers: the password is embedded in the connection string, "
            "where every other user of this machine can read it with `ps`, and where "
            f"your shell has already recorded it. Prefer {PASSWORD_ENV} or "
            f"{PASSWORD_FILE_ENV}.\n"
        )
        return url

    # Read the environment first either way, so a password file with loose
    # permissions is reported even when this particular connection has no use
    # for it.
    password = _password_from_environment()
    if password is None or not url.username:
        # A password means nothing without a user to authenticate. File-backed
        # engines such as SQLite have neither, and setting one on their URL
        # produces something SQLAlchemy refuses outright.
        return url
    return url.set(password=password)


def load_query(dsn: str, query: str) -> pd.DataFrame:
    """Run one SELECT against a database and return the canonical DataFrame."""
    label = redact(dsn)
    try:
        from sqlalchemy import create_engine, text
    except ImportError as exc:
        raise InputFormatError(
            "Reading a database directly needs SQLAlchemy and a driver, which are an "
            "optional extra:\n"
            "    pip install 'ln3d-pipeline[mysql]'\n"
            "  On an Alliance cluster, from the wheelhouse:\n"
            "    pip install --no-index SQLAlchemy PyMySQL\n"
            "  Or export the query's result to CSV/TSV and pass that file instead."
        ) from exc

    engine = create_engine(_connection_url(dsn))
    try:
        with engine.connect() as connection:
            result = connection.execute(text(query))
            columns = list(result.keys())
            # Converted here rather than by pandas, so this module's
            # "everything is text" promise holds for SQL too. Left to pandas,
            # an integer id column becomes a number -- and one NULL in it makes
            # the column float, turning an id of 1234 into "1234.0".
            rows = [["" if value is None else str(value) for value in row] for row in result]
    except InputFormatError:
        raise
    except Exception as exc:
        raise InputFormatError(f"Could not read from {label}: {exc}") from exc
    finally:
        engine.dispose()

    if not columns:
        raise InputFormatError(f"The query against {label} returned no columns.")

    return _canonicalise(pd.DataFrame(rows, columns=columns, dtype=str), label)


def load_source(source, *, query: Optional[str] = None) -> pd.DataFrame:
    """Read a ligand/target database, whether it is a file or a database.

    `source` is either a path to a file in a supported format, or a
    connection string. A connection string additionally needs `query` -- the
    SELECT that produces the canonical columns.
    """
    if looks_like_dsn(source):
        if not query:
            raise InputFormatError(
                f"{redact(source)} is a database connection string, so it needs a "
                "query too. Pass --sql-query with a file containing the SELECT; "
                "examples/sql/extract_drugbank.sql is a template."
            )
        return load_query(str(source), query)
    if query:
        raise InputFormatError(
            f"--sql-query was given, but {source} is a file rather than a database "
            "connection string. Supply one or the other, not both."
        )
    return load_table(source)
