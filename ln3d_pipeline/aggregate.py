"""
Storing predicted structures without exhausting the file count.

**Space is not what stops large runs here; file count is.** `/scratch` on
this cluster allows a million files, and a 400,000-case run needs roughly
1.6 million by the arithmetic in `ln3dp-estimate`. The run dies partway
through on file creation, with most of its compute already spent.

So structures go into containers. Three are offered, and the choice is a
real one rather than a preference:

| backend | random access | compression | crash safety |
|---|---|---|---|
| `sqlite` | by key | zlib per blob | **atomic commit** |
| `zip` | by name | deflate | a damaged central directory loses everything |
| `files` | native | none | nothing to damage |

`sqlite` is the default, and crash safety is why rather than ergonomics. A
container is written while a farm job may be killed by walltime at any
moment. SQLite's commit is atomic: the row is there or it is not. A zip
appended to and interrupted can leave a central directory that no longer
describes its contents, which takes the *whole archive* with it rather than
the one entry being written. `files` stays available precisely so a run can
fall back to today's behaviour if an archive is ever suspected.

HDF5 is the reflexive HPC answer and is the wrong one here: structures are
variable-length text, which is what HDF5 is worst at, and it would add a
dependency to store strings.

## Concurrency: one container per writer, merged afterwards

Consolidation runs *inside* the farm, many metajobs at once, so a single
shared container would mean lock contention or a corrupt archive. This
pipeline already solved that problem once -- each metajob writes its own
`RESULTS/results.$METAJOB_ID.csv` and `combine_results.py` merges them
afterwards -- and this follows the same shape. `merge()` is the equivalent
step, and for SQLite it is `ATTACH DATABASE` plus one `INSERT ... SELECT`.

## The reader is not optional

An archive nobody can get a single structure out of is worse than loose
files. `read()` and the `extract` entry point exist for that, and
`cleanup_source_yamls.verify_case_complete_for_deletion` -- which opens a
structure and checks it begins with `data_` -- reads through the aggregator
rather than off disk.
"""

import hashlib
import json
import sqlite3
import zlib
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

#: Backends, in the order `--output-format` presents them.
SQLITE = "sqlite"
ZIP = "zip"
FILES = "files"
FORMATS = (SQLITE, ZIP, FILES)

DEFAULT_FORMAT = SQLITE

#: zlib level. 6 is the default and the right trade here: structures are
#: text and compress about five-fold, and the marginal gain from 9 is small
#: against its cost per case at scale.
COMPRESSION_LEVEL = 6

SCHEMA = """
CREATE TABLE IF NOT EXISTS structures (
    ligand_id  TEXT NOT NULL,          -- '' for an apo case
    target_id  TEXT NOT NULL,
    format     TEXT NOT NULL,          -- 'cif' or 'pdb'
    compressed INTEGER NOT NULL,       -- zlib
    content    BLOB NOT NULL,
    bytes      INTEGER NOT NULL,       -- uncompressed size
    sha256     TEXT NOT NULL,          -- so a truncated write is detectable
    PRIMARY KEY (ligand_id, target_id)
);
"""


class AggregateError(RuntimeError):
    """A structure that could not be stored or retrieved."""


def _key(pair) -> Tuple[str, str]:
    """Normalise a `(ligand, target)` pair, allowing an absent ligand."""
    ligand, target = pair
    ligand = "" if ligand is None else str(ligand)
    target = str(target)
    if not target:
        raise AggregateError("a structure needs a target id")
    return ligand, target


def locator(kind: str, container, pair) -> str:
    """How `final_results.csv` names a structure inside a container.

    A path column that stopped resolving would make every structure
    unfindable, so the column keeps pointing at something openable: the
    container, then the key within it.
    """
    ligand, target = _key(pair)
    if kind == FILES:
        return str(container)
    return f"{container}::{ligand}/{target}"


def parse_locator(value: str) -> Tuple[str, Optional[Tuple[str, str]]]:
    """`(container, pair)` from a locator, or `(path, None)` for a file."""
    text = str(value)
    if "::" not in text:
        return text, None
    container, _, key = text.rpartition("::")
    ligand, _, target = key.partition("/")
    return container, (ligand, target)


@dataclass
class Stored:
    """What a container holds for one pair."""

    pair: Tuple[str, str]
    format: str
    bytes: int
    sha256: str


class Aggregator:
    """Where a run's predicted structures go.

    `write` takes a path because the backend produced a file; `read`
    returns bytes because the caller wants content, not a path it would
    then have to clean up.
    """

    kind = ""

    def write(self, pair, path, structure_format: str = "") -> Stored:
        raise NotImplementedError

    def read(self, pair) -> bytes:
        raise NotImplementedError

    def contains(self, pair) -> bool:
        raise NotImplementedError

    def pairs(self) -> Iterator[Tuple[str, str]]:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _format_of(path, declared: str = "") -> str:
    if declared:
        return declared.lower().lstrip(".")
    suffix = Path(path).suffix.lower().lstrip(".")
    return suffix or "cif"


class SqliteAggregator(Aggregator):
    """One SQLite file. The default, for crash safety."""

    kind = SQLITE

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(self.path))
        self._db.executescript(SCHEMA)
        self._db.commit()

    def write(self, pair, path, structure_format: str = "") -> Stored:
        ligand, target = _key(pair)
        raw = Path(path).read_bytes()
        if not raw.strip():
            raise AggregateError(
                f"{path} is empty; storing it would record a result that has "
                f"no structure in it"
            )
        digest = hashlib.sha256(raw).hexdigest()
        blob = zlib.compress(raw, COMPRESSION_LEVEL)
        self._db.execute(
            "INSERT OR REPLACE INTO structures "
            "(ligand_id, target_id, format, compressed, content, bytes, sha256) "
            "VALUES (?, ?, ?, 1, ?, ?, ?)",
            (ligand, target, _format_of(path, structure_format), blob,
             len(raw), digest),
        )
        # Commit per write rather than batching. A farm job can be killed by
        # walltime at any moment, and an uncommitted batch is a case that
        # ran, cost GPU time, and left nothing behind.
        self._db.commit()
        return Stored(pair=(ligand, target),
                      format=_format_of(path, structure_format),
                      bytes=len(raw), sha256=digest)

    def read(self, pair) -> bytes:
        ligand, target = _key(pair)
        row = self._db.execute(
            "SELECT content, compressed, bytes, sha256 FROM structures "
            "WHERE ligand_id = ? AND target_id = ?", (ligand, target),
        ).fetchone()
        if row is None:
            raise AggregateError(f"no structure for {ligand}/{target} in {self.path}")
        content, compressed, size, digest = row
        raw = zlib.decompress(content) if compressed else content
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
            # The reason sha256 is stored at all: a truncated or corrupted
            # blob otherwise reads as a shorter, syntactically fine
            # structure.
            raise AggregateError(
                f"{ligand}/{target} in {self.path} does not match its "
                f"recorded checksum; the container is damaged"
            )
        return raw

    def contains(self, pair) -> bool:
        ligand, target = _key(pair)
        return self._db.execute(
            "SELECT 1 FROM structures WHERE ligand_id = ? AND target_id = ?",
            (ligand, target),
        ).fetchone() is not None

    def pairs(self) -> Iterator[Tuple[str, str]]:
        for ligand, target in self._db.execute(
            "SELECT ligand_id, target_id FROM structures ORDER BY target_id, ligand_id"
        ):
            yield (ligand, target)

    def close(self) -> None:
        self._db.commit()
        self._db.close()


class ZipAggregator(Aggregator):
    """One zip archive. Random access by name, and no new dependency."""

    kind = ZIP

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # allowZip64 because 400,000 entries is far past the classic 65,535
        # limit, and ZIP_DEFLATED because zipfile's default is *no*
        # compression -- a silent way to store five times more than needed.
        self._zip = zipfile.ZipFile(
            self.path, "a" if self.path.exists() else "w",
            compression=zipfile.ZIP_DEFLATED, allowZip64=True,
        )
        self._names = set(self._zip.namelist())

    def _name(self, pair, structure_format: str = "cif") -> str:
        ligand, target = _key(pair)
        return f"{ligand}/{target}.{structure_format}"

    def write(self, pair, path, structure_format: str = "") -> Stored:
        ligand, target = _key(pair)
        raw = Path(path).read_bytes()
        if not raw.strip():
            raise AggregateError(f"{path} is empty")
        fmt = _format_of(path, structure_format)
        name = self._name(pair, fmt)
        if name not in self._names:
            self._zip.writestr(name, raw)
            self._names.add(name)
        return Stored(pair=(ligand, target), format=fmt, bytes=len(raw),
                      sha256=hashlib.sha256(raw).hexdigest())

    def _find(self, pair) -> Optional[str]:
        ligand, target = _key(pair)
        prefix = f"{ligand}/{target}."
        for name in self._names:
            if name.startswith(prefix):
                return name
        return None

    def read(self, pair) -> bytes:
        name = self._find(pair)
        if name is None:
            raise AggregateError(f"no structure for {pair} in {self.path}")
        return self._zip.read(name)

    def contains(self, pair) -> bool:
        return self._find(pair) is not None

    def pairs(self) -> Iterator[Tuple[str, str]]:
        for name in sorted(self._names):
            ligand, _, rest = name.partition("/")
            target = Path(rest).stem
            if target:
                yield (ligand, target)

    def close(self) -> None:
        self._zip.close()


class FileAggregator(Aggregator):
    """Loose files, as the pipeline wrote them before containers existed.

    Kept so a run can fall back to today's behaviour, and so the comparison
    between backends stays honest -- an interface with one implementation
    is a guess dressed up as a design.
    """

    kind = FILES

    def __init__(self, path):
        self.root = Path(path)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, pair, structure_format: str = "cif") -> Path:
        ligand, target = _key(pair)
        stem = f"{ligand}_{target}" if ligand else target
        return self.root / f"{stem}.{structure_format}"

    def write(self, pair, path, structure_format: str = "") -> Stored:
        ligand, target = _key(pair)
        raw = Path(path).read_bytes()
        if not raw.strip():
            raise AggregateError(f"{path} is empty")
        fmt = _format_of(path, structure_format)
        self._path(pair, fmt).write_bytes(raw)
        return Stored(pair=(ligand, target), format=fmt, bytes=len(raw),
                      sha256=hashlib.sha256(raw).hexdigest())

    def _find(self, pair) -> Optional[Path]:
        ligand, target = _key(pair)
        stem = f"{ligand}_{target}" if ligand else target
        for candidate in sorted(self.root.glob(f"{stem}.*")):
            if candidate.is_file():
                return candidate
        return None

    def read(self, pair) -> bytes:
        found = self._find(pair)
        if found is None:
            raise AggregateError(f"no structure for {pair} under {self.root}")
        return found.read_bytes()

    def contains(self, pair) -> bool:
        return self._find(pair) is not None

    def pairs(self) -> Iterator[Tuple[str, str]]:
        for candidate in sorted(self.root.iterdir()):
            if not candidate.is_file():
                continue
            stem = candidate.stem
            ligand, _, target = stem.rpartition("_")
            yield (ligand, target or stem)


def open_aggregator(kind: str, path) -> Aggregator:
    """The aggregator for a format name."""
    kind = (kind or DEFAULT_FORMAT).lower()
    if kind == SQLITE:
        return SqliteAggregator(path)
    if kind == ZIP:
        return ZipAggregator(path)
    if kind == FILES:
        return FileAggregator(path)
    raise AggregateError(
        f"unknown output format {kind!r}; known: {', '.join(FORMATS)}"
    )


def merge(kind: str, sources: Sequence, destination) -> int:
    """Combine per-writer containers into one. Returns rows merged.

    The same shape as `combine_results.py` merging per-metajob CSVs, and for
    the same reason: many writers during the run, one artefact after it.
    """
    kind = (kind or DEFAULT_FORMAT).lower()
    sources = [Path(s) for s in sources if Path(s).exists()]
    if kind == SQLITE:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(str(destination))
        db.executescript(SCHEMA)
        merged = 0
        for source in sources:
            db.execute("ATTACH DATABASE ? AS source", (str(source),))
            cursor = db.execute(
                "INSERT OR REPLACE INTO structures "
                "SELECT * FROM source.structures"
            )
            merged += cursor.rowcount if cursor.rowcount > 0 else 0
            db.commit()
            db.execute("DETACH DATABASE source")
        db.commit()
        db.close()
        return merged

    with open_aggregator(kind, destination) as target:
        merged = 0
        for source in sources:
            with open_aggregator(kind, source) as origin:
                for pair in list(origin.pairs()):
                    if kind == FILES and target.contains(pair):
                        continue
                    data = origin.read(pair)
                    scratch = Path(destination).parent / "_merge_tmp"
                    scratch.write_bytes(data)
                    target.write(pair, scratch)
                    scratch.unlink(missing_ok=True)
                    merged += 1
        return merged


# --- getting structures back out -------------------------------------------

def find_container(run_dir) -> Tuple[str, Path]:
    """`(format, path)` of a run's consolidated container.

    Looked up rather than assumed, so a run made with `--output-format zip`
    can still be read by someone who does not know that.
    """
    consolidated = Path(run_dir) / "consolidated"
    for kind, name in ((SQLITE, "structures.sqlite"), (ZIP, "structures.zip")):
        candidate = consolidated / name
        if candidate.is_file():
            return kind, candidate
    for directory in (consolidated / "cif", consolidated / "structures"):
        if directory.is_dir():
            return FILES, directory
    raise AggregateError(
        f"no structure container under {consolidated}; expected "
        f"structures.sqlite, structures.zip or a cif/ directory"
    )


def sniff_format(data: bytes) -> str:
    """`cif` or `pdb`, from the bytes themselves.

    An mmCIF file begins with a `data_` block header and a PDB file does
    not, which is enough and does not depend on a suffix the container has
    no room for.
    """
    return "cif" if data.lstrip().startswith(b"data_") else "pdb"


def container_format(container) -> str:
    """Which backend a container path belongs to, from its suffix."""
    suffix = Path(container).suffix.lstrip(".").lower()
    return suffix if suffix in (SQLITE, ZIP) else (FILES if Path(container).is_dir() else SQLITE)


@contextmanager
def as_file(location, structure_format: str = ""):
    """A real filesystem path for a structure, however it is stored.

    Most of what reads a structure is a third-party tool that takes a path:
    PoseBusters, DockQ, a REST upload's file handle. Those cannot be handed
    a container key, and the alternative -- each of them learning to test
    whether the column is a path or a locator -- is how a check gets written
    four times and wrong once.

    A loose path is yielded unchanged and is *not* deleted afterwards; only
    a structure this had to extract is cleaned up. Yielding a copy in both
    cases would be tidier to implement and would mean a caller holding the
    path after the block had a file in one case and not the other.
    """
    container, pair = parse_locator(str(location))
    if pair is None:
        path = Path(container)
        if not path.is_file():
            # Asked for a file and there is none. Raising rather than
            # yielding a path that does not exist means a caller cannot
            # quietly treat "structure gone" as "nothing to do" -- which is
            # how a case that genuinely succeeded disappears from a report.
            raise AggregateError(f"no structure at {container}")
        yield path
        return

    import shutil
    import tempfile

    with open_aggregator(container_format(container), container) as store:
        data = store.read(pair)
    ligand, target = pair
    stem = f"{ligand}_{target}" if ligand else target
    directory = tempfile.mkdtemp(prefix="ln3dp-structure-")
    try:
        path = Path(directory) / f"{stem}.{structure_format or sniff_format(data)}"
        path.write_bytes(data)
        yield path
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def extract(run_dir, out_dir, pair=None, limit: Optional[int] = None) -> List[Path]:
    """Write structures back out as ordinary files. Returns what was written."""
    kind, container = find_container(run_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    with open_aggregator(kind, container) as store:
        wanted = [tuple(pair)] if pair else list(store.pairs())
        for index, key in enumerate(wanted):
            if limit is not None and index >= limit:
                break
            data = store.read(key)
            ligand, target = _key(key)
            stem = f"{ligand}_{target}" if ligand else target
            suffix = "cif" if data.lstrip().startswith(b"data_") else "pdb"
            destination = out_dir / f"{stem}.{suffix}"
            destination.write_bytes(data)
            written.append(destination)
    return written


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Get predicted structures out of a run's container."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--out", required=True, help="where to write them")
    parser.add_argument("--pair", nargs=2, metavar=("LIGAND", "TARGET"),
                        help="one pair; use '' for an apo case's ligand")
    parser.add_argument("--all", action="store_true",
                        help="every structure in the run")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    if not args.pair and not args.all:
        parser.error("give --pair LIGAND TARGET, or --all")

    try:
        written = extract(args.run_dir, args.out, pair=args.pair,
                          limit=args.limit)
    except AggregateError as exc:
        print(f"cannot extract: {exc}")
        return 1
    print(json.dumps({"written": len(written),
                      "out": str(Path(args.out).resolve())}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
