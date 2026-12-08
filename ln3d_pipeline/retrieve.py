"""
Fetch an existing structure for every target in a run (paper section 2.4).

    python -m ln3d_pipeline.retrieve <run_dir>
    python -m ln3d_pipeline.retrieve <run_dir> --workers 4

**Must run where there is internet -- a login node, not a compute node.**
This is the same constraint that puts MSA precompute on a login node, and
for the same reason, so the two belong at the same point in a run.

What it does: for each distinct target, walk the section 2.4 hierarchy
(solved structure, then predicted, then homology model), download the winner
once, and record where it came from and how well it fits. Downstream stages
then have the option of using a real structure instead of folding the
sequence again -- which is the whole point of the section, and also what
HADDOCK3 needs, since it docks structures and cannot fold anything.

Two files are written:

* `<run_dir>/structures/<Target ID>.<cif|pdb>` -- the coordinates
* `<run_dir>/structures.csv` -- one row per target, carrying provenance:
  which service, which entry, the method, the resolution or confidence, and
  how much of *our* query sequence the structure actually covers

**Nothing is rejected here.** A structure covering 44.9% of its target is
recorded as covering 44.9%, not dropped. Whether that is usable depends on
where the binding site sits and on what the study is for, and neither is
knowable from this layer. The manifest exists so that decision can be made
with the numbers in hand rather than by assumption.

Work is per *distinct target*, not per pair. The historical DrugBank run has
18,932 pairs across far fewer targets, and a structure is a property of the
target alone.
"""

import argparse
import csv
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from ln3d_pipeline.connectors.structures import (
    HttpClient,
    StructureHit,
    UniProtSource,
    default_sources,
    resolve_structure,
)
from ln3d_pipeline.schema import TARGET_ID_COLUMN, TARGET_SEQUENCE_COLUMN

#: The official UniProt accession pattern. A target identified some other way
#: -- the example database has `PDB-1MEL-2` -- has no accession to look up,
#: and is reported as such rather than guessed at.
UNIPROT_ACCESSION = re.compile(
    r"[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}"
)

#: Deliberately low. These are free public services that the whole field
#: depends on, and a structure retrieval is a once-per-run cost measured in
#: minutes either way. MSA precompute defaults to 8 because ColabFold is
#: built for that load; PDBe, AlphaFold DB and UniProt are not ours to
#: saturate.
DEFAULT_WORKERS = 4

MANIFEST_FIELDS = [
    TARGET_ID_COLUMN, "status", "source", "identifier", "format", "path",
    "method", "resolution", "confidence", "coverage", "query_coverage",
    "query_match", "query_source", "uniprot_from", "uniprot_to",
    "retrieved", "url",
]

#: Where the sequence the fit was judged against came from. The distinction
#: matters: "exact" against a construct the run will actually model means
#: something different from "exact" against the canonical UniProt entry, and
#: a reader cannot tell them apart from the verdict alone.
QUERY_FROM_INPUT = "input"
QUERY_FROM_UNIPROT = "uniprot"


@dataclass
class RetrievalResult:
    """What happened to one target."""

    target_id: str
    status: str
    hit: Optional[StructureHit] = None
    path: Optional[Path] = None
    query_source: str = ""

    @property
    def ok(self) -> bool:
        # "found" means resolved but deliberately not downloaded
        # (--no-download), which is a success for a survey.
        return self.status in ("ok", "cached", "found")


def looks_like_accession(target_id: str) -> bool:
    return bool(UNIPROT_ACCESSION.fullmatch((target_id or "").strip()))


def targets_from_run(run_dir: Path) -> Dict[str, str]:
    """{target id: sequence} for every distinct target in a run's input.csv.

    Reads the canonical `input.csv` Stage A writes rather than the original
    source, so this sees exactly the rows the run is modelling -- already
    parsed, canonicalised and type-resolved, whatever format they arrived in.
    """
    input_csv = Path(run_dir) / "input.csv"
    if not input_csv.is_file():
        raise FileNotFoundError(
            f"{input_csv} not found. Retrieval reads the canonical input Stage A "
            f"writes, so run generate_yamls first."
        )

    targets: Dict[str, str] = {}
    with open(input_csv, newline="") as f:
        for row in csv.DictReader(f):
            target_id = (row.get(TARGET_ID_COLUMN) or "").strip()
            if target_id and target_id not in targets:
                targets[target_id] = (row.get(TARGET_SEQUENCE_COLUMN) or "").strip()
    return targets


def cached_structure(cache_dir: Path, target_id: str) -> Optional[Path]:
    """An already-downloaded structure for this target, in any format."""
    for candidate in sorted(cache_dir.glob(f"{target_id}.*")):
        if candidate.suffix.lower() in (".cif", ".pdb") and candidate.stat().st_size:
            return candidate
    return None


def retrieve_one(
    target_id: str,
    sequence: str,
    cache_dir: Path,
    sources=None,
    uniprot: Optional[UniProtSource] = None,
    recorded: Optional[dict] = None,
    download: bool = True,
) -> RetrievalResult:
    """Resolve and download one target's structure.

    Every failure is a status rather than an exception: one unreachable
    service or one odd accession must not stop a run of thousands. The
    distinction between the failure modes is kept because they call for
    different responses -- `no_accession` is a data question for whoever
    built the input, `not_found` is simply a target nobody has solved, and
    `failed` is worth retrying later.

    `download=False` resolves and records without fetching coordinates. A
    survey -- "how many of our targets have a solved structure at all?" --
    needs only the manifest, and downloading gigabytes of structures to
    answer it would waste our disk and a public archive's bandwidth alike.

    `recorded` is this target's row from a previous manifest, if there is
    one. **A cached file is only treated as done when its provenance was
    recorded too.** A coordinate file on disk with no record of which service
    and which entry it came from is not a usable scientific result -- nobody
    can cite it or check it -- so a structure whose record was lost is
    resolved again to restore it. The file itself is kept; only the lookup
    is repeated, which is one or two requests.
    """
    existing = cached_structure(cache_dir, target_id)
    have_provenance = bool((recorded or {}).get("source"))
    if existing is not None and have_provenance:
        return RetrievalResult(target_id, "cached", path=existing)

    if not looks_like_accession(target_id):
        return RetrievalResult(target_id, "no_accession")

    query, query_source = sequence, QUERY_FROM_INPUT if sequence else ""
    if not query:
        # Nothing to judge the structure's fit against. Rather than report
        # every target as "unchecked", fall back to the canonical UniProt
        # sequence: "does this structure cover the whole protein?" is a
        # weaker question than "does it cover the construct we are
        # modelling", but it is a real one, and it is the question section
        # 2.4's hierarchy is actually choosing between. The manifest records
        # which sequence was used so the two cannot be confused.
        canonical = (uniprot if uniprot is not None else UniProtSource()).sequence(target_id)
        if canonical:
            query, query_source = canonical, QUERY_FROM_UNIPROT

    try:
        hit = resolve_structure(target_id, query, sources, uniprot)
    except Exception as exc:  # noqa: BLE001 - one target must not stop the rest
        return RetrievalResult(target_id, f"failed: {type(exc).__name__}: {exc}")

    if hit is None:
        return RetrievalResult(target_id, "not_found")

    # The coordinates are already here; only the record was missing.
    if existing is not None:
        return RetrievalResult(target_id, "ok", hit=hit, path=existing,
                               query_source=query_source)

    if not download:
        return RetrievalResult(target_id, "found", hit=hit, query_source=query_source)

    try:
        source = next(s for s in (sources or default_sources()) if s.name == hit.source)
        content = source.download(hit)
    except Exception as exc:  # noqa: BLE001
        return RetrievalResult(target_id, f"failed: download: {exc}", hit=hit,
                               query_source=query_source)

    if not content:
        return RetrievalResult(target_id, "failed: download returned nothing",
                               hit=hit, query_source=query_source)

    # Write to a temporary name and rename into place, so an interrupted run
    # cannot leave a half-written file that the next run then treats as
    # cached. Rename is atomic within a filesystem.
    destination = cache_dir / f"{target_id}.{hit.format}"
    partial = destination.with_suffix(destination.suffix + ".partial")
    partial.write_bytes(content)
    partial.rename(destination)

    return RetrievalResult(target_id, "ok", hit=hit, path=destination,
                           query_source=query_source)


def manifest_row(result: RetrievalResult) -> dict:
    hit = result.hit
    row = {
        TARGET_ID_COLUMN: result.target_id,
        "status": result.status,
        "path": str(result.path) if result.path else "",
    }
    if hit is None:
        return row
    row.update({
        "source": hit.source, "identifier": hit.identifier, "format": hit.format,
        "method": hit.method or "", "resolution": hit.resolution or "",
        "confidence": hit.confidence or "", "coverage": hit.coverage or "",
        "query_coverage": "" if hit.query_coverage is None else round(hit.query_coverage, 4),
        "query_match": hit.query_match or "unchecked",
        "query_source": result.query_source,
        "uniprot_from": hit.uniprot_range[0] if hit.uniprot_range else "",
        "uniprot_to": hit.uniprot_range[1] if hit.uniprot_range else "",
        "retrieved": hit.retrieved, "url": hit.url,
    })
    return row


def load_manifest(path: Path) -> Dict[str, dict]:
    """A previous run's manifest, keyed by target id. Empty if there is none."""
    path = Path(path)
    if not path.is_file():
        return {}
    with open(path, newline="") as f:
        return {
            row[TARGET_ID_COLUMN]: row
            for row in csv.DictReader(f)
            if row.get(TARGET_ID_COLUMN)
        }


def write_manifest(results, path: Path, previous: Optional[Dict[str, dict]] = None) -> None:
    """Write the manifest, carrying provenance forward for cached targets.

    A cached result has no `hit` -- nothing was resolved, the file was
    already on disk -- so its row would otherwise be written with empty
    source, identifier, method and resolution. That would mean **re-running
    retrieval erases the record of where every structure came from**, which
    is the one thing the manifest exists to preserve: a reviewer asking which
    PDB entry a result rests on would find a blank column.

    So the previous manifest is read first and its provenance merged in. The
    live status still wins, because that describes this run.
    """
    previous = previous or {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for result in sorted(results, key=lambda r: r.target_id):
            row = manifest_row(result)
            if result.hit is None:
                recorded = previous.get(result.target_id)
                if recorded:
                    merged = dict(recorded)
                    merged.update({k: v for k, v in row.items() if v != ""})
                    row = merged
            writer.writerow(row)


def summarise(results, previous: Optional[Dict[str, dict]] = None
              ) -> Tuple[Dict[str, int], Dict[str, int], int]:
    """(status counts, source counts, number of poorly-covered hits).

    `previous` is the prior manifest, so a resumed run still reports which
    service each structure came from. Without it a second run would show an
    empty "Retrieved" table, which reads as though nothing had been found.
    """
    previous = previous or {}
    statuses: Dict[str, int] = {}
    sources: Dict[str, int] = {}
    poor = 0
    for result in results:
        key = result.status.split(":")[0]
        statuses[key] = statuses.get(key, 0) + 1

        source_name, coverage = None, None
        if result.hit:
            source_name = result.hit.source
            coverage = result.hit.query_coverage
        elif result.target_id in previous:
            recorded = previous[result.target_id]
            source_name = recorded.get("source") or None
            try:
                coverage = float(recorded["query_coverage"])
            except (KeyError, TypeError, ValueError):
                coverage = None

        if source_name:
            sources[source_name] = sources.get(source_name, 0) + 1
        if coverage is not None and coverage < 0.9:
            poor += 1
    return statuses, sources, poor


def run(run_dir: Path, *, workers: int = DEFAULT_WORKERS,
        structure_dir: Optional[Path] = None, download: bool = True) -> list:
    run_dir = Path(run_dir)
    cache_dir = Path(structure_dir) if structure_dir else run_dir / "structures"
    cache_dir.mkdir(parents=True, exist_ok=True)

    targets = targets_from_run(run_dir)
    manifest = run_dir / "structures.csv"
    previous = load_manifest(manifest)
    print(f"Distinct targets: {len(targets)}", flush=True)

    # One HTTP client and one UniProt cache shared across workers: the
    # accession cache is the point, since many targets resolve against the
    # same entries and each lookup is a request to a free service.
    http = HttpClient()
    sources = default_sources(http)
    uniprot = UniProtSource(http)

    results = []
    started = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(retrieve_one, tid, seq, cache_dir, sources, uniprot,
                        previous.get(tid), download): tid
            for tid, seq in targets.items()
        }
        for done, future in enumerate(as_completed(futures), start=1):
            target_id = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:  # noqa: BLE001
                results.append(RetrievalResult(target_id, f"failed: {exc}"))
            if done % 25 == 0 or done == len(targets):
                elapsed = time.time() - started
                print(f"  [{done}/{len(targets)}] {elapsed/60:.1f} min", flush=True)

    write_manifest(results, manifest, previous)

    statuses, sources_used, poor = summarise(results, previous)
    print("\nRetrieved:")
    for name, count in sorted(sources_used.items(), key=lambda kv: -kv[1]):
        print(f"  {count:>6}  {name}")
    print("Outcomes:")
    for name, count in sorted(statuses.items(), key=lambda kv: -kv[1]):
        print(f"  {count:>6}  {name}")
    if poor:
        print(
            f"\n  {poor} structure(s) cover less than 90% of their query sequence."
            f"\n  Nothing was discarded -- see query_coverage in {manifest.name}"
            f"\n  and decide per target, since what matters is whether the"
            f"\n  binding site is present, not the fraction alone."
        )
    print(f"\nManifest: {manifest}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="Run directory containing input.csv")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"Concurrent requests (default: {DEFAULT_WORKERS}; "
                             f"these are free public services)")
    parser.add_argument("--no-download", action="store_true",
                        help="Resolve and record without fetching coordinates. "
                             "For surveying what exists.")
    parser.add_argument("--structure-dir", type=Path, default=None,
                        help="Where to cache structures (default: <run_dir>/structures). "
                             "Point several runs at one directory to share the cache.")
    args = parser.parse_args()

    results = run(args.run_dir, workers=args.workers,
                  structure_dir=args.structure_dir, download=not args.no_download)
    return 0 if any(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
