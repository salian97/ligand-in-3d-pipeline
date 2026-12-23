"""
The MSA cache as a container, for the same reason the structures are.

One `<msa_key>.csv` per distinct protein sequence is cheap for a run with
2,790 targets and ruinous for one that folds 400,000 single sequences, where
the cache approaches one file per case. It is the last of Phase 20's three
file-count problems: outputs went into a container, inputs stopped being
written at all, and this is what remains.

**Deliberately the same machinery**, `ln3d_pipeline.aggregate`, rather than a
second storage layer. The problem is identical -- many small blobs keyed by
a short id, written by something that may be killed at any moment -- and a
separate implementation would mean a separate set of crash-safety bugs to
find. An MSA is keyed as the pair `("", msa_key)`: the aggregator's key is a
two-part name and an MSA has only one, which is exactly the shape an apo
case already uses.

**Written through a temporary file, not directly.** `boltz.main.compute_msa`
writes `<msa_dir>/<uid>.csv` itself and cannot be asked to do otherwise, so
precompute lets it, then packs the result and removes the loose copy. With
eight workers the cache holds eight files at a time instead of 400,000.
"""

from pathlib import Path
from typing import Dict, Iterable, Optional, Set

from ln3d_pipeline import aggregate

#: An MSA has a single-part key; the aggregator's is a pair. The empty
#: ligand slot is the same convention an apo case uses, so nothing special
#: is needed to store or read one.
def key_for(msa_key: str):
    return ("", str(msa_key))


def container_path(run_dir, kind: str = aggregate.SQLITE) -> Path:
    """Where a run's packed MSA cache lives, beside the loose one."""
    return Path(run_dir) / f"msa_cache.{kind}"


def find_container(run_dir) -> Optional[Path]:
    """The run's packed cache, or None if it kept loose files.

    Discovered rather than configured, so a job that was not told which mode
    the run used still reads it correctly.
    """
    for kind in (aggregate.SQLITE, aggregate.ZIP):
        candidate = container_path(run_dir, kind)
        if candidate.is_file():
            return candidate
    return None


def kind_of(container) -> str:
    return aggregate.container_format(container)


def sniff_msa_format(data: bytes) -> str:
    """`a3m` or `csv`, from the bytes themselves.

    A container has no room for a suffix. For structures that is harmless --
    `cif` and `pdb` are told apart the same way -- but an alignment's format
    is not cosmetic: Boltz chooses its parser from the file's extension, so
    an a3m written back out as `.csv` is a parse error at best and a silent
    misread at worst.

    An a3m is FASTA, so its first non-blank byte is `>`. ColabFold's csv
    begins with a header row.
    """
    return "a3m" if data.lstrip()[:1] == b">" else "csv"


def pack(container, kind: str, msa_key: str, path) -> None:
    """Move one computed MSA into the container.

    Write, read back, then delete -- the same order consolidation uses, and
    for the same reason: the loose file is the only copy until the container
    has verifiably taken it.

    The format is taken from the file being packed rather than assumed to be
    csv: the ColabFold server writes csv and the local MMseqs2 search writes
    a3m, and a cache may hold both if a run changed provider.
    """
    path = Path(path)
    fmt = path.suffix.lstrip(".").lower() or "csv"
    with aggregate.open_aggregator(kind, container) as store:
        stored = store.write(key_for(msa_key), path, structure_format=fmt)
        if len(store.read(key_for(msa_key))) != stored.bytes:
            raise aggregate.AggregateError(
                f"MSA {msa_key} did not read back intact; leaving {path} in place"
            )
    path.unlink(missing_ok=True)


def have(container, kind: str) -> Set[str]:
    """Which sequences the container already holds.

    Read once up front rather than asked per sequence: precompute checks
    every entry before starting, and one query beats 400,000.
    """
    if not Path(container).exists():
        return set()
    with aggregate.open_aggregator(kind, container) as store:
        return {target for _, target in store.pairs()}


def extract(container, kind: str, keys: Iterable[str], destination) -> Dict[str, Path]:
    """Write the named MSAs out as files, and say where they went."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}
    with aggregate.open_aggregator(kind, container) as store:
        for msa_key in keys:
            pair = key_for(msa_key)
            if not store.contains(pair):
                continue
            blob = store.read(pair)
            # Named from its own contents, so the file that comes out is the
            # one `precomputed_msa_path` will go on to find.
            path = destination / f"{msa_key}.{sniff_msa_format(blob)}"
            path.write_bytes(blob)
            written[msa_key] = path
    return written
