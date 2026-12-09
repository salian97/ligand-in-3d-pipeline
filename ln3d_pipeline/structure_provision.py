"""
Getting *unbound* coordinates for the partners HADDOCK3 docks (section 2.9).

HADDOCK3 docks structures; the input table carries sequences. Something has
to bridge that, and where it sits in the pipeline is the whole design
question this module answers.

**The observation that makes it tractable: an unbound structure depends on
one sequence, not on a pair.** An antibody's Fv does not change according to
which antigen it will be docked against, and neither does the antigen. So
structures are keyed by sequence and shared across every pair that uses them
-- exactly like the MSA cache, and for the same reason. A set of antibody
complexes against one target needs that target folded once, not once per
antibody.

**Why that matters more than deduplication.** Folding is GPU work and
HADDOCK3 docking is CPU work, so they cannot run in the same farm: a CPU
farm cannot fold, and asking for GPUs on a docking farm would hold cards
idle for hours. Because structures are per-sequence, provisioning is a
*planning* step that runs before any farm is built, which splits cleanly
into:

1. resolve everything already available -- a path in the input, or a
   structure the section 2.4 hierarchy can retrieve. Neither needs a GPU.
2. whatever is left is a list of **unique sequences to fold**, which becomes
   one Boltz-2 GPU farm.
3. the HADDOCK3 CPU farm is submitted with a Slurm dependency on that farm,
   so it starts only once the coordinates exist.

Had structures been per-pair, step 2 would have been "fold inside the
docking job", which a CPU farm cannot do.

**Three sources, highest precedence first** -- the same shape as
`connectors.paratope`, and deliberately so:

* `Ligand Structure` / `Target Structure` in the input. Used as given.
* Retrieval over the section 2.4 hierarchy: experimental PDB, then
  AlphaFold DB, then SWISS-MODEL. Free, and better than folding.
* Boltz-2. The agreed default when nothing else supplies a structure.

Every resolved structure records which of the three it came from, so a
result can always say where its coordinates originated.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

#: Provenance labels, recorded per structure and carried into the results.
FROM_INPUT = "input"
FROM_RETRIEVAL = "retrieved"
FROM_PREDICTION = "predicted"

#: Which half of a case a structure is for. The antibody is the *ligand* in
#: this pipeline's vocabulary and the antigen is the *target*, which reads
#: backwards the first time and matches the rest of the schema.
ROLE_LIGAND = "ligand"
ROLE_TARGET = "target"


class StructureUnavailable(RuntimeError):
    """No structure could be obtained, and none can be predicted either."""


def structure_key(chains) -> str:
    """A stable key for one partner's sequence(s).

    Matches `msa_handler.msa_key`'s convention -- sha256, first 16 hex
    characters -- so the two caches look alike on disk and nobody has to
    remember which is which.

    Chain *order* is part of the key: an antibody given heavy|light is not
    the same input as light|heavy, and Boltz-2 would fold them into
    structures with swapped chain ids. Sorting here would silently merge
    them and hand HADDOCK3 restraints against the wrong segid.
    """
    if isinstance(chains, str):
        chains = [chains]
    normalised = "|".join("".join(str(c).split()).upper() for c in chains)
    if not normalised:
        raise StructureUnavailable("cannot key an empty sequence")
    return hashlib.sha256(normalised.encode()).hexdigest()[:16]


@dataclass
class ResolvedStructure:
    """One partner's coordinates, and where they came from."""

    key: str
    path: Optional[Path]
    source: str
    detail: str = ""

    @property
    def available(self) -> bool:
        return self.path is not None and Path(self.path).is_file()


@dataclass
class StructureNeed:
    """A unique sequence that must be folded, with the rows that want it."""

    key: str
    chains: List[str]
    role: str
    wanted_by: List[str] = field(default_factory=list)

    @property
    def is_multi_chain(self) -> bool:
        return len(self.chains) > 1


@dataclass
class StructurePlan:
    """What is already available, and what must be folded before docking."""

    resolved: Dict[str, ResolvedStructure] = field(default_factory=dict)
    to_predict: Dict[str, StructureNeed] = field(default_factory=dict)
    refusals: Dict[str, str] = field(default_factory=dict)

    @property
    def needs_prefold(self) -> bool:
        """Whether a GPU folding pass must run before the docking farm."""
        return bool(self.to_predict)

    def summary(self) -> Dict[str, int]:
        counts = {FROM_INPUT: 0, FROM_RETRIEVAL: 0, FROM_PREDICTION: 0}
        for entry in self.resolved.values():
            counts[entry.source] = counts.get(entry.source, 0) + 1
        counts[FROM_PREDICTION] += len(self.to_predict)
        return counts


# --- the cache --------------------------------------------------------------

def cache_paths(cache_dir, key: str):
    """`(structure, provenance)` paths for a key."""
    cache_dir = Path(cache_dir)
    return cache_dir / f"{key}.pdb", cache_dir / f"{key}.json"


def looks_like_mmcif(path) -> bool:
    """Whether a file is mmCIF rather than PDB, by content not by suffix.

    A suffix is a claim; the bytes are the fact. Retrieval writes whatever a
    service sent and a mislabelled file would otherwise reach HADDOCK3,
    which reads PDB and would parse an mmCIF into zero atoms rather than
    failing outright.
    """
    path = Path(path)
    try:
        head = path.read_text(errors="replace")[:4000]
    except OSError:
        return False
    return head.lstrip().startswith("data_") or "_atom_site." in head


def convert_to_pdb(source_path, destination, venv=None) -> Path:
    """mmCIF -> PDB, using HADDOCK3's own `pdb_fromcif`.

    **Why HADDOCK3's tool and not biopython**, which is already a dependency
    here: the same reason the restraints come from `haddock-restraints` and
    accessibility from `calc_accessibility`. The file is being produced
    *for* HADDOCK3, so the program that will read it should be the one that
    writes it. Biopython's PDBIO also fails quietly on structures that
    exceed PDB's fixed-width fields, which is exactly the case where a
    second opinion is least welcome.
    """
    from ln3d_pipeline.config import cluster_settings
    from ln3d_pipeline.connectors.base import run_in_venv, venv_python

    root = Path(venv or cluster_settings.HADDOCK3_VENV).expanduser()
    if venv_python(root) is None:
        raise StructureUnavailable(
            f"{Path(source_path).name} is mmCIF and HADDOCK3 docks PDB, but "
            f"HADDOCK3 is not installed at {root} to convert it; run "
            f"`ln3dp-doctor`"
        )
    finished = run_in_venv(root, ["pdb_fromcif", str(Path(source_path))])
    if finished.returncode != 0 or not finished.stdout.strip():
        raise StructureUnavailable(
            f"could not convert {Path(source_path).name} from mmCIF: "
            f"{(finished.stderr or finished.stdout).strip()[-400:]}"
        )
    if "ATOM" not in finished.stdout and "HETATM" not in finished.stdout:
        # A conversion that yields no atoms is worse than a failed one: the
        # file exists, docking runs, and nothing is there to dock.
        raise StructureUnavailable(
            f"converting {Path(source_path).name} produced no atoms"
        )
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(finished.stdout)
    return destination


def store(cache_dir, key: str, source_path, provenance: str,
          detail: str = "", venv=None) -> ResolvedStructure:
    """Put a structure in the cache, with a note saying where it came from.

    The provenance sidecar is not bookkeeping for its own sake. A cached
    structure is reused across every pair with that sequence, so "was this
    retrieved from the PDB or folded?" is a question about dozens of results
    at once, and it cannot be recovered later from the coordinates alone.

    **This is also where format is normalised, and it is the right place
    for it.** All three sources can deliver mmCIF -- RCSB serves `.cif`,
    AlphaFold DB serves either, and Boltz-2 writes mmCIF -- while HADDOCK3
    reads PDB. Every structure enters the cache through this one function,
    so converting here gives the cache a single invariant: everything in it
    is PDB, ready to dock. Converting in the docking runner instead would
    re-convert a shared structure once per pair, which is precisely what
    the cache exists to avoid.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target, sidecar = cache_paths(cache_dir, key)
    source_path = Path(source_path)
    data = source_path.read_bytes()
    if not data.strip():
        raise StructureUnavailable(
            f"{source_path} is empty, so it would cache a structure that "
            f"silently docks nothing"
        )

    original_format = "pdb"
    if looks_like_mmcif(source_path):
        original_format = "cif"
        convert_to_pdb(source_path, target, venv=venv)
    else:
        target.write_bytes(data)

    sidecar.write_text(json.dumps({
        "key": key, "source": provenance, "detail": detail,
        "origin": str(source_path), "original_format": original_format,
    }, indent=2) + "\n")
    return ResolvedStructure(key=key, path=target, source=provenance, detail=detail)


def lookup(cache_dir, key: str) -> Optional[ResolvedStructure]:
    """A cached structure for this key, or None."""
    structure, sidecar = cache_paths(cache_dir, key)
    if not structure.is_file():
        return None
    source, detail = FROM_PREDICTION, ""
    if sidecar.is_file():
        try:
            note = json.loads(sidecar.read_text())
            source = note.get("source", source)
            detail = note.get("detail", "")
        except (ValueError, OSError):
            # A damaged sidecar must not hide a usable structure; the
            # coordinates are the thing that matters.
            pass
    return ResolvedStructure(key=key, path=structure, source=source, detail=detail)


# --- planning ---------------------------------------------------------------

def _chains_for(row: dict, role: str) -> List[str]:
    from ln3d_pipeline.schema import (
        LIGAND_SEQUENCE_COLUMN, TARGET_SEQUENCE_COLUMN, sequence_chains,
    )
    column = LIGAND_SEQUENCE_COLUMN if role == ROLE_LIGAND else TARGET_SEQUENCE_COLUMN
    return [c for c in sequence_chains(row.get(column, "")) if c]


def _declared_path(row: dict, role: str) -> str:
    from ln3d_pipeline.schema import (
        LIGAND_STRUCTURE_COLUMN, TARGET_STRUCTURE_COLUMN,
    )
    column = LIGAND_STRUCTURE_COLUMN if role == ROLE_LIGAND else TARGET_STRUCTURE_COLUMN
    return str(row.get(column, "") or "").strip()


def _row_label(row: dict) -> str:
    from ln3d_pipeline.schema import LIGAND_ID_COLUMN, TARGET_ID_COLUMN
    return f"{row.get(LIGAND_ID_COLUMN, '?')}/{row.get(TARGET_ID_COLUMN, '?')}"


def plan_structures(rows: Sequence[dict], cache_dir,
                    retriever=None, roles=(ROLE_LIGAND, ROLE_TARGET)) -> StructurePlan:
    """Decide where every partner's coordinates will come from.

    Writes nothing except through `retriever`, and folds nothing: the point
    is to know, before any farm is built, which sequences need a GPU.

    `retriever` is called as `retriever(row, role) -> path or None`. It is
    injected rather than imported so this stays testable without network
    access, and so a caller can disable retrieval for an offline run.
    """
    plan = StructurePlan()
    for row in rows:
        label = _row_label(row)
        for role in roles:
            chains = _chains_for(row, role)
            if not chains:
                plan.refusals[f"{label}:{role}"] = (
                    f"no sequence for the {role}, so no structure can be "
                    f"obtained or folded"
                )
                continue
            key = structure_key(chains)
            if key in plan.resolved or key in plan.to_predict:
                if key in plan.to_predict:
                    plan.to_predict[key].wanted_by.append(label)
                continue

            declared = _declared_path(row, role)
            if declared:
                path = Path(declared).expanduser()
                if not path.is_file():
                    plan.refusals[f"{label}:{role}"] = (
                        f"the {role} structure {declared!r} given in the input "
                        f"does not exist"
                    )
                    continue
                plan.resolved[key] = store(
                    cache_dir, key, path, FROM_INPUT, "given in the input"
                )
                continue

            cached = lookup(cache_dir, key)
            if cached is not None:
                plan.resolved[key] = cached
                continue

            if retriever is not None:
                try:
                    fetched = retriever(row, role)
                except Exception as exc:  # a retrieval failure is not fatal
                    fetched = None
                    plan.refusals.setdefault(
                        f"{label}:{role}", f"retrieval failed: {exc}"
                    )
                if fetched:
                    plan.resolved[key] = store(
                        cache_dir, key, fetched, FROM_RETRIEVAL,
                        "section 2.4 hierarchy",
                    )
                    plan.refusals.pop(f"{label}:{role}", None)
                    continue

            plan.to_predict[key] = StructureNeed(
                key=key, chains=chains, role=role, wanted_by=[label],
            )
    return plan


def prefold_cases(plan: StructurePlan) -> Dict[str, List[str]]:
    """`{key: chains}` for every sequence that must be folded.

    One Boltz-2 case per unique sequence, named by its key, so the folded
    output lands back in the cache under the same name the docking step will
    look it up by.
    """
    return {key: list(need.chains) for key, need in sorted(plan.to_predict.items())}


#: Extensions a folding backend may emit, in the order we prefer them.
#: Boltz-2 writes mmCIF; HADDOCK3 reads PDB, so a conversion is needed and
#: `ingest_prefolded` records which file it took rather than guessing later.
PREDICTED_SUFFIXES = (".pdb", ".cif")


def ingest_prefolded(plan: StructurePlan, prefold_out_dir, cache_dir) -> Dict[str, str]:
    """Move a folding farm's output into the structure cache, by key.

    The prefold farm is an ordinary Boltz-2 farm: it knows nothing about
    docking and does no special consolidation. The mapping from "what the
    folding farm wrote" to "what the docking step looks up" lives here, in
    one place, rather than being spread between a farm runner and a
    consolidation stage.

    Returns `{key: reason}` for the ones that could **not** be ingested, so
    a caller can fail those cases with a reason rather than docking against
    a structure that was never written -- which still produces output, and
    is the failure mode worth the most care here.
    """
    prefold_out_dir = Path(prefold_out_dir)
    missing: Dict[str, str] = {}
    for key, need in sorted(plan.to_predict.items()):
        if lookup(cache_dir, key) is not None:
            continue
        candidates = []
        for suffix in PREDICTED_SUFFIXES:
            candidates += sorted(prefold_out_dir.glob(f"**/{key}*{suffix}"))
        chosen = next((c for c in candidates if c.is_file() and c.stat().st_size), None)
        if chosen is None:
            missing[key] = (
                f"the folding farm produced no structure for {key} "
                f"({need.role}, {len(need.chains)} chain(s)); "
                f"{len(need.wanted_by)} case(s) wanted it"
            )
            continue
        store(cache_dir, key, chosen, FROM_PREDICTION,
              f"folded, from {chosen.name}")
    return missing


def resolve_for_row(row: dict, cache_dir, role: str) -> ResolvedStructure:
    """The cached structure for one partner of one row.

    Used by the docking runner, after folding has happened. Raises rather
    than returning a missing path: docking against coordinates that do not
    exist still writes output, so an absent structure must stop the case.
    """
    chains = _chains_for(row, role)
    if not chains:
        raise StructureUnavailable(f"the {role} has no sequence")
    key = structure_key(chains)
    found = lookup(cache_dir, key)
    if found is None or not found.available:
        raise StructureUnavailable(
            f"no structure for the {role} (key {key}); it was neither given "
            f"in the input, retrieved, nor folded"
        )
    return found


# --- the pipeline stage ----------------------------------------------------
#
# Runs on a LOGIN node, between Stage A and MSA precompute. That slot is
# forced by two facts and is not a preference:
#
#   * retrieval needs the internet, and Stage A runs under sbatch on a
#     compute node, which has none;
#   * the prefold YAMLs this writes need MSAs, and precompute runs after
#     Stage A -- so writing them here means they are covered for free,
#     while writing them in Stage B would leave them with no alignment and
#     no way to compute one.

#: Subdirectory prefix for folding-only cases, so they are identifiable at a
#: glance in `yamls/` and in a farm's table.dat.
PREFOLD_SUBDIR_PREFIX = "prefold"


def default_retriever(cache_dir):
    """Adapter from the section 2.4 hierarchy to `plan_structures`.

    Only the target is looked up. An antibody has no accession to look up --
    it is a construct, not a database entry -- so asking would be a
    guaranteed round trip to `no_accession`. A user who does have an
    antibody structure supplies it with `Ligand Structure`.
    """
    def retrieve(row, role):
        if role != ROLE_TARGET:
            return None
        from ln3d_pipeline.retrieve import retrieve_one
        from ln3d_pipeline.schema import TARGET_ID_COLUMN, TARGET_SEQUENCE_COLUMN

        target_id = str(row.get(TARGET_ID_COLUMN, "") or "").strip()
        if not target_id:
            return None
        result = retrieve_one(
            target_id,
            str(row.get(TARGET_SEQUENCE_COLUMN, "") or "").strip(),
            cache_dir=Path(cache_dir),
        )
        return result.path
    return retrieve


def prefold_yaml(chains: Sequence[str]) -> dict:
    """A Boltz-2 case that folds these chains and nothing else.

    No ligand and therefore no affinity block -- there is no binder. The
    chain ids are assigned in the order given, which is why
    `structure_key` treats order as significant.
    """
    from ln3d_pipeline.framework.yaml_builder import YAMLBuilder
    from string import ascii_uppercase

    entities = [
        YAMLBuilder.build_entity("protein", ascii_uppercase[i], sequence=chain)
        for i, chain in enumerate(chains)
    ]
    return YAMLBuilder.build_complex(entities, [])


def write_prefold_yamls(plan: StructurePlan, yaml_root, chunk_size: int = 20):
    """Write one folding case per unique sequence. Returns `{subdir: [stems]}`.

    Cases are named `<n>__<key>` -- the empty ligand slot meaning "nothing
    is bound to this" -- so the folded output lands back under the key the
    docking step looks it up by, with no second mapping to keep in step.
    """
    import yaml as _yaml

    yaml_root = Path(yaml_root)
    written: Dict[str, List[str]] = {}
    keys = sorted(plan.to_predict)
    for index, key in enumerate(keys):
        subdir = f"{PREFOLD_SUBDIR_PREFIX}_{index // max(chunk_size, 1):03d}"
        directory = yaml_root / subdir
        directory.mkdir(parents=True, exist_ok=True)
        stem = f"{index}__{key}"
        (directory / f"{stem}.yaml").write_text(
            _yaml.safe_dump(prefold_yaml(plan.to_predict[key].chains),
                            sort_keys=False)
        )
        written.setdefault(subdir, []).append(stem)
    return written


def _append_subdirectory_key(run_dir: Path, subdirs: Sequence[str]) -> None:
    """Register folding subdirectories so Stage B builds them into a farm.

    Backend `boltz`, because that is what folds them -- and because the farm
    ordering then holds the HADDOCK3 farm behind this one automatically,
    rather than needing a second mechanism.
    """
    import csv as _csv

    path = Path(run_dir) / "subdirectory_key.csv"
    existing, fieldnames = [], ["subdir_code", "target_id", "backend"]
    if path.is_file():
        with open(path, newline="") as handle:
            reader = _csv.DictReader(handle)
            fieldnames = list(reader.fieldnames or fieldnames)
            existing = list(reader)
    known = {r.get("subdir_code") for r in existing}
    for subdir in subdirs:
        if subdir in known:
            continue
        row = {name: "" for name in fieldnames}
        row.update({"subdir_code": subdir, "target_id": "", "backend": "boltz"})
        existing.append(row)
    with open(path, "w", newline="") as handle:
        writer = _csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing)


def _append_protein_chains(run_dir: Path, plan: StructurePlan) -> int:
    """Add folding chains to the MSA work list.

    Without this, precompute would still find the YAMLs by scanning, but
    `protein_chains.csv` is the list it prefers -- and a chain missing from
    it is a chain Boltz is handed with no alignment on a compute node that
    cannot build one.
    """
    import csv as _csv
    from ln3d_pipeline.framework.msa_handler import msa_key

    path = Path(run_dir) / "protein_chains.csv"
    counts: Dict[str, dict] = {}
    if path.is_file():
        with open(path, newline="") as handle:
            for row in _csv.DictReader(handle):
                counts[row["msa_key"]] = {
                    "msa_key": row["msa_key"],
                    "n_chains": int(row.get("n_chains") or 0),
                    "sequence": row.get("sequence", ""),
                }
    added = 0
    for need in plan.to_predict.values():
        for chain in need.chains:
            key = msa_key(chain)
            entry = counts.setdefault(
                key, {"msa_key": key, "n_chains": 0, "sequence": chain}
            )
            entry["n_chains"] += 1
            added += 1
    with open(path, "w", newline="") as handle:
        writer = _csv.DictWriter(handle, fieldnames=["msa_key", "n_chains", "sequence"])
        writer.writeheader()
        writer.writerows(counts[k] for k in sorted(counts))
    return added


def rows_needing_structures(rows: Sequence[dict]) -> List[dict]:
    """The rows whose backend docks rather than folds.

    Asked of the registry rather than by testing for "antibody", so a future
    docking backend is covered without editing this.
    """
    from ln3d_pipeline.connectors import PREDICTORS, resolve_backend
    from ln3d_pipeline.schema import (
        LIGAND_TYPE_COLUMN, PREDICTION_BACKEND_COLUMN,
        antibody_format, epitope_known,
    )

    wanted = []
    for row in rows:
        predictor, _reason = resolve_backend(
            str(row.get(LIGAND_TYPE_COLUMN, "") or ""),
            str(row.get(PREDICTION_BACKEND_COLUMN, "") or "").strip(),
            antibody_format(row),
            epitope_known(row),
        )
        if predictor is not None and not predictor.produces_structures_for_docking:
            wanted.append(row)
    return wanted


def provision(run_dir, retrieve: bool = True, chunk_size: int = 20) -> dict:
    """Plan structures for a run and write whatever must be folded."""
    import csv as _csv

    run_dir = Path(run_dir)
    input_csv = run_dir / "input.csv"
    if not input_csv.is_file():
        raise StructureUnavailable(
            f"{input_csv} does not exist; run Stage A first"
        )
    with open(input_csv, newline="") as handle:
        rows = rows_needing_structures(list(_csv.DictReader(handle)))

    cache = run_dir / "structures"
    if not rows:
        return {"rows": 0, "folding": 0, "resolved": {}, "subdirs": []}

    retriever = default_retriever(cache) if retrieve else None
    plan = plan_structures(rows, cache, retriever=retriever)

    written = write_prefold_yamls(plan, run_dir / "yamls", chunk_size)
    if written:
        _append_subdirectory_key(run_dir, sorted(written))
        _append_protein_chains(run_dir, plan)

    report = {
        "rows": len(rows),
        "folding": len(plan.to_predict),
        "resolved": plan.summary(),
        "subdirs": sorted(written),
        "refusals": plan.refusals,
    }
    (run_dir / "structure_provision.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Resolve unbound structures for docking cases, and write "
                    "folding cases for whatever is left. Run on a LOGIN node, "
                    "between Stage A and MSA precompute."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--no-retrieve", action="store_true",
                        help="skip the section 2.4 hierarchy and fold everything")
    parser.add_argument("--chunk-size", type=int, default=20)
    args = parser.parse_args(argv)

    report = provision(args.run_dir, retrieve=not args.no_retrieve,
                       chunk_size=args.chunk_size)
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
