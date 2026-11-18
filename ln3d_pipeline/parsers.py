"""
Multi-format input loading: CSV, TSV, JSON, XML and Excel to one canonical
DataFrame.

The pipeline accepts a ligand/target database in whichever format its source
exports. `load_table` is the single door they all come through: it picks a
reader by file suffix, folds the headings to the canonical schema, and
returns a frame that is identical no matter which format it came from. Every
stage downstream reads that one shape and needs to know nothing about the
original file.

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
import re
from pathlib import Path
from typing import List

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
    """
    try:
        return pd.read_xml(path, parser="etree", dtype=str)
    except Exception as error:
        raise InputFormatError(
            f"{path} could not be read as XML records: {error}\n"
            f"  Expected one element per ligand/target pair, each wrapping the "
            f"field elements, inside a single root element."
        ) from error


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
        + ".\n  A MySQL database should be exported to one of these first -- see "
        "examples/sql/ for the query used to export DrugBank."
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


def _order_columns(frame: pd.DataFrame) -> pd.DataFrame:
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


def load_table(path) -> pd.DataFrame:
    """
    Read a ligand/target database in any supported format into one canonical
    DataFrame, or raise InputFormatError explaining why it cannot be.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input database not found: {path}")

    frame = _read_by_suffix(path)
    frame = frame.rename(columns=canonicalize_headings(frame.columns))
    frame = _rename_extras(frame, path)
    frame = _normalise_values(frame)
    frame = _order_columns(frame)
    _validate(frame, path)
    return frame
