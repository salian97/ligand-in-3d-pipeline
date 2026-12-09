"""
Run one antibody--antigen docking case with HADDOCK3 (paper section 2.9).

**Structurally simpler than `af2_runner`, and for one reason:** HADDOCK3 is
used purely as a command-line program, so nothing has to be imported inside
its virtualenv. Everything here runs in *this* project's interpreter and
shells out, where AlphaFold2 needed a second entry point executed by its own
Python.

What one case involves:

1. find the row this YAML came from, by parsing its stem back into a
   (ligand, target) pair;
2. resolve both partners' coordinates from the structure cache -- supplied,
   retrieved or folded, all already decided by `structure_provision`;
3. resolve the paratope -- input column, ProABC-2, or CDR ∩ accessibility;
4. build the ambiguous restraints and the workflow config;
5. run HADDOCK3;
6. report the best model and its score.

Every failure is a reason code from `config.retry_policy.REASON_DECISIONS`.
Each one there is PERMANENT_FAIL, which is deliberate: none of them is a
transient resource problem, and a retry would spend another twelve-hour CPU
allocation reaching the identical conclusion.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

#: Reason codes this runner emits. Every one is already mapped in
#: `config.retry_policy`, which raises on an unmapped code -- so the table
#: leads the runner rather than following it.
REASON_NO_STRUCTURE = "NO_STRUCTURE"
REASON_NO_RESTRAINTS = "NO_RESTRAINTS"
REASON_UNSUPPORTED = "UNSUPPORTED_ANTIBODY"
REASON_CNS = "CNS_FAILURE"
REASON_EXCEPTION = "EXCEPTION"

#: Chain ids after preparation. **HADDOCK3 assigns one segment id per input
#: file**, so a paired antibody cannot keep its heavy and light chains
#: separate -- both get relabelled to the molecule's single segment, their
#: residue numbers then collide, and CNS aborts while reading coordinates
#: with "attempt to enter duplicate residue". So the antibody is merged into
#: one chain and its light chain renumbered out of the way.
ANTIBODY_CHAIN = "B"
ANTIGEN_CHAIN = "A"

#: What the light chain's residue numbers are shifted by when the two chains
#: are merged. 1000 matches BonvinLab's own antibody protocol, whose prepared
#: antibody runs 1-128 for the heavy chain and 1001-1128 for the light.
#:
#: The shift is the one place in this connector where an arithmetic slip is
#: silent: a paratope residue written into the restraints at the wrong number
#: restrains a real residue that simply is not the one meant, and the docking
#: completes and scores normally.
LIGHT_CHAIN_OFFSET = 1000

#: Columns written per docked case.
RESULT_FIELDS = (
    "case", "structure_path", "haddock_score", "cluster_id", "rank",
    "n_models", "paratope_source", "paratope_residues",
    "antibody_source", "antigen_source",
)


class CaseFailure(RuntimeError):
    """A case that cannot be docked, carrying its reason code."""

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


# --- reading HADDOCK3's output ---------------------------------------------

def read_structure_list(path) -> List[dict]:
    """Parse a HADDOCK3 structure list (`rank/model_name/score/cluster_id`).

    Written by `write_structure_list`, sorted by HADDOCK score ascending --
    **lower is better**, which is the opposite of every confidence score
    elsewhere in this pipeline. Sorting these the familiar way would report
    the worst model as the best one, and nothing downstream would notice.
    """
    rows = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if not row.get("model_name"):
                continue
            try:
                score = float(row["score"])
            except (TypeError, ValueError, KeyError):
                continue
            rows.append({
                "rank": int(row.get("rank") or 0),
                "model_name": row["model_name"],
                "score": score,
                "cluster_id": (row.get("cluster_id") or "").strip(),
            })
    return sorted(rows, key=lambda r: r["score"])


def _locate_model(run_dir, step, model_name: str) -> Optional[Path]:
    """Find a model file named in a ranked list.

    The list and the models are not necessarily in the same directory: a
    clustering module ranks models that a refinement module wrote, and
    HADDOCK3 may compress them (`clean = true` gzips module output) or leave
    them where they were made. Searching only beside the list would make a
    perfectly good run report NO_OUTPUT.

    Looked for in order of specificity -- the step itself, then any step --
    so a name that happens to exist in two places resolves to the one the
    list belongs to.
    """
    stem = Path(model_name).stem
    for directory in (step, Path(run_dir)):
        exact = directory / model_name
        if exact.is_file():
            return exact
        for candidate in sorted(directory.glob(f"**/{stem}*")):
            # Skip companions like .con contact files; keep .pdb and .pdb.gz.
            if candidate.is_file() and ".pdb" in candidate.name:
                return candidate
    return None


def find_best_model(run_dir) -> dict:
    """The best-scoring model of a finished HADDOCK3 run.

    Searches the numbered module directories in reverse, so the *last*
    stage that produced a ranked list wins -- the models there have been
    through refinement, where an earlier stage's have not.
    """
    run_dir = Path(run_dir)
    steps = sorted(
        (d for d in run_dir.iterdir() if d.is_dir() and re.match(r"^\d+_", d.name)),
        key=lambda d: int(d.name.split("_", 1)[0]),
        reverse=True,
    )
    for step in steps:
        for listing in sorted(step.glob("*.tsv")):
            rows = read_structure_list(listing)
            if not rows:
                continue
            best = rows[0]
            model = _locate_model(run_dir, step, best["model_name"])
            if model is not None:
                return {
                    "structure_path": str(model),
                    "haddock_score": best["score"],
                    "cluster_id": best["cluster_id"],
                    "rank": best["rank"],
                    "n_models": len(rows),
                    "step": step.name,
                }
    raise CaseFailure(
        "NO_OUTPUT",
        f"HADDOCK3 finished but no module in {run_dir} produced a ranked "
        f"model list",
    )


# --- preparing one case -----------------------------------------------------

def chains_in_pdb(path) -> List[str]:
    """Chain ids present in a PDB, in the order they first appear."""
    seen: List[str] = []
    with open(path) as handle:
        for line in handle:
            if line.startswith(("ATOM", "HETATM")) and len(line) > 21:
                chain = line[21]
                if chain not in seen:
                    seen.append(chain)
    return seen


def has_segids(path) -> bool:
    """Whether a PDB carries segment identifiers (columns 73-76)."""
    with open(path) as handle:
        for line in handle:
            if line.startswith(("ATOM", "HETATM")):
                return bool(line[72:76].strip())
    return False


def prepare_molecule(source, destination, chain: Optional[str] = None,
                     venv=None) -> Path:
    """Give a PDB the chain and segment ids HADDOCK3's restraints address.

    Two steps, and the second one is the whole reason this function exists.

    Several steps, each for a failure a real docking run produced. The
    per-step reasoning is in the code below; what they have in common is
    that none of them is detectable from the file in isolation -- the PDB
    and the restraints are each individually valid, and HADDOCK3 reports
    the result as a percentage of missing output rather than as anything
    naming the cause.

    The two found by running real jobs:

    * **No segment ids.** HADDOCK's AIR restraints address `segid`, not
      chain, and a PDB from the RCSB or a folding model has columns 73-76
      blank. Every restraint then matches nothing, CNS generates zero
      models, and rigid-body fails with "100.00% of output was not
      generated".
    * **Restarting atom serial numbers.** A heavy+light antibody assembled
      from two sources has serials that restart mid-file; preprocessing
      rejects it and topology generation produces one molecule out of two.
    """
    from ln3d_pipeline.config import cluster_settings
    from ln3d_pipeline.connectors.base import run_in_venv

    root = Path(venv or cluster_settings.HADDOCK3_VENV).expanduser()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(Path(source).read_bytes())

    # Order matters. Discard anything CNS will not build topology for, then
    # renumber, then set identities last so nothing afterwards disturbs them.
    steps = [
        # Waters, ions and ligands: topology generation fails on them, and
        # an unbound partner should not carry the other one's cofactors
        # anyway.
        ["pdb_delhetatm"],
        # One conformer per atom. Alternate locations make duplicate atoms.
        ["pdb_selaltloc"],
        # Insertion codes are legal and common in antibody numbering, but
        # CNS cannot address them.
        ["pdb_fixinsert"],
        # Normalise record order and formatting.
        ["pdb_tidy", "-strict"],
        # Renumber atoms from 1. A multi-chain file assembled from several
        # sources -- which is exactly what a heavy+light antibody often is --
        # has serial numbers that restart mid-file, and preprocessing
        # rejects it.
        ["pdb_reatom"],
    ]
    if chain is not None:
        steps.append(["pdb_chain", f"-{chain}"])
    # Last, and the one that is not cosmetic: HADDOCK's restraints address
    # segid, not chain, and a PDB from the RCSB or a folding model has
    # columns 73-76 blank. Without this every restraint matches nothing.
    steps.append(["pdb_chainxseg"])

    for step in steps:
        finished = run_in_venv(root, step + [str(destination)])
        if finished.returncode != 0 or not finished.stdout.strip():
            raise CaseFailure(
                REASON_EXCEPTION,
                f"{step[0]} failed on {destination.name}: "
                f"{(finished.stderr or finished.stdout).strip()[-300:]}",
            )
        destination.write_text(finished.stdout)

    if not has_segids(destination):
        raise CaseFailure(
            REASON_EXCEPTION,
            f"{destination.name} still has no segment ids, so every restraint "
            f"would match nothing and the run would fail at rigid-body",
        )
    return destination


# Kept for callers that only want the rename.
def set_chain(source, destination, chain: str, venv=None) -> Path:
    return prepare_molecule(source, destination, chain=chain, venv=venv)


def merge_antibody_chains(source, destination, chains: List[str],
                          offset: int = LIGHT_CHAIN_OFFSET,
                          chain: str = ANTIBODY_CHAIN, venv=None) -> Path:
    """Merge a paired antibody into one chain, renumbering as it goes.

    HADDOCK3 gives one segment id per input file, so heavy and light cannot
    stay on separate chains. Merging them naively is worse than useless --
    heavy 1-218 and light 1-214 would collide on every shared number -- so
    each chain after the first is shifted by `offset`, which is what
    BonvinLab's own protocol does.

    Returns the merged path. The caller must shift paratope residues the
    same way; see `shift_residues`.
    """
    from ln3d_pipeline.config import cluster_settings
    from ln3d_pipeline.connectors.base import run_in_venv

    root = Path(venv or cluster_settings.HADDOCK3_VENV).expanduser()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pieces = []

    for index, source_chain in enumerate(chains):
        piece = destination.parent / f"_chain_{index}.pdb"
        finished = run_in_venv(root, ["pdb_selchain", f"-{source_chain}",
                                      str(Path(source))])
        if finished.returncode != 0 or not finished.stdout.strip():
            raise CaseFailure(
                REASON_EXCEPTION,
                f"could not select chain {source_chain}: "
                f"{(finished.stderr or finished.stdout).strip()[-300:]}",
            )
        piece.write_text(finished.stdout)

        if index:
            finished = run_in_venv(root, ["pdb_shiftres", f"-{offset * index}",
                                          str(piece)])
            if finished.returncode != 0 or not finished.stdout.strip():
                raise CaseFailure(
                    REASON_EXCEPTION,
                    f"could not renumber chain {source_chain}: "
                    f"{(finished.stderr or finished.stdout).strip()[-300:]}",
                )
            piece.write_text(finished.stdout)

        finished = run_in_venv(root, ["pdb_chain", f"-{chain}", str(piece)])
        if finished.returncode != 0 or not finished.stdout.strip():
            raise CaseFailure(REASON_EXCEPTION,
                              f"could not set chain on {piece.name}")
        piece.write_text(finished.stdout)
        pieces.append(str(piece))

    finished = run_in_venv(root, ["pdb_merge", *pieces])
    if finished.returncode != 0 or not finished.stdout.strip():
        raise CaseFailure(
            REASON_EXCEPTION,
            f"could not merge antibody chains: "
            f"{(finished.stderr or finished.stdout).strip()[-300:]}",
        )
    destination.write_text(finished.stdout)
    for piece in pieces:
        Path(piece).unlink(missing_ok=True)

    # Renumber atoms and set segment ids on the merged result.
    for step in (["pdb_reatom"], ["pdb_chainxseg"]):
        finished = run_in_venv(root, step + [str(destination)])
        if finished.returncode != 0 or not finished.stdout.strip():
            raise CaseFailure(REASON_EXCEPTION,
                              f"{step[0]} failed on the merged antibody")
        destination.write_text(finished.stdout)
    return destination


def shift_residues(per_chain: Dict[str, List[int]], chains: List[str],
                   offset: int = LIGHT_CHAIN_OFFSET) -> List[int]:
    """Paratope residues in the merged antibody's numbering.

    The chain at index *i* of `chains` was shifted by `offset * i` during
    the merge, so its residues shift the same way. Residues on a chain that
    is not part of the antibody are dropped rather than guessed at.
    """
    moved: List[int] = []
    for index, chain in enumerate(chains):
        for residue in per_chain.get(chain, []):
            moved.append(int(residue) + offset * index)
    return sorted(set(moved))


def body_restraints(structure, destination, venv=None) -> Path:
    """Distance restraints holding a merged antibody's two halves together.

    Merging heavy and light into one chain with a numbering gap leaves
    HADDOCK3 seeing two disconnected bodies, free to drift apart during
    docking -- and a run where they do still produces models and scores, so
    nothing looks wrong. `haddock3-restraints restrain_bodies` writes the
    CA-CA distances that prevent it. BonvinLab's protocol passes these on
    every docking module, which is what `unambig_fname` is for.
    """
    from ln3d_pipeline.config import cluster_settings
    from ln3d_pipeline.connectors.base import run_in_venv

    root = Path(venv or cluster_settings.HADDOCK3_VENV).expanduser()
    finished = run_in_venv(root, ["haddock3-restraints", "restrain_bodies",
                                  str(Path(structure))])
    if finished.returncode != 0:
        raise CaseFailure(
            REASON_NO_RESTRAINTS,
            f"could not build body restraints for {Path(structure).name}: "
            f"{(finished.stderr or finished.stdout).strip()[-300:]}",
        )
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(finished.stdout)
    return destination


def row_for_case(stem: str, input_csv) -> dict:
    """The input row a case stem came from."""
    from ln3d_pipeline.schema import (
        LIGAND_ID_COLUMN, TARGET_ID_COLUMN, parse_case_stem,
    )

    case = parse_case_stem(stem)
    if case is None:
        raise CaseFailure(
            "BAD_INPUT", f"{stem!r} is not a case filename this pipeline writes"
        )
    with open(input_csv, newline="") as handle:
        for row in csv.DictReader(handle):
            if (str(row.get(LIGAND_ID_COLUMN, "")).strip() == (case.ligand_id or "")
                    and str(row.get(TARGET_ID_COLUMN, "")).strip() == case.target_id):
                return row
    raise CaseFailure(
        "BAD_INPUT",
        f"no row in {Path(input_csv).name} matches case {stem!r} "
        f"({case.ligand_id}/{case.target_id})",
    )


def prepare_case(stem: str, row: dict, cache_dir, work_dir, **options) -> dict:
    """Everything HADDOCK3 needs for one case, written to `work_dir`."""
    from ln3d_pipeline import structure_provision as sp
    from ln3d_pipeline.connectors import paratope as pt
    from ln3d_pipeline.connectors.antibody import (
        RestraintsUnavailable, restraint_spec, write_ambig_tbl,
    )
    from ln3d_pipeline.connectors.haddock3_config import (
        ConfigInvalid, write_config,
    )
    from ln3d_pipeline.schema import epitope_residues

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        antibody = sp.resolve_for_row(row, cache_dir, sp.ROLE_LIGAND)
        antigen = sp.resolve_for_row(row, cache_dir, sp.ROLE_TARGET)
    except sp.StructureUnavailable as exc:
        raise CaseFailure(REASON_NO_STRUCTURE, str(exc)) from exc

    venv = options.get("haddock3_venv")

    cleaned = prepare_molecule(antibody.path, work_dir / "_antibody_raw.pdb",
                               venv=venv)
    source_chains = chains_in_pdb(cleaned)
    if not source_chains:
        raise CaseFailure(
            REASON_NO_STRUCTURE,
            f"the antibody structure for {stem} contains no atoms",
        )

    # One segment per input file, so a paired antibody is merged onto one
    # chain with each chain after the first renumbered clear of the one
    # before it. A single-domain antibody passes through unchanged.
    antibody_pdb = merge_antibody_chains(
        cleaned, work_dir / "antibody.pdb", source_chains, venv=venv,
    )
    antigen_pdb = prepare_molecule(
        antigen.path, work_dir / "antigen.pdb", chain=ANTIGEN_CHAIN, venv=venv,
    )

    # Paratope. Chains are named for what they are, which is what ProABC-2
    # and the CDR ranges both key on.
    # Resolve the paratope against the *pre-merge* structure, so predictions
    # and input columns are both in the numbering the user supplied.
    chain_map = {chain: ("H" if i == 0 else "L")
                 for i, chain in enumerate(source_chains)}
    try:
        found = pt.resolve_paratope(
            row, structure=cleaned, work_dir=work_dir / "paratope",
            chains=chain_map, haddock3_venv=venv,
            proabc2_venv=options.get("proabc2_venv"),
        )
    except pt.ParatopeUnavailable as exc:
        raise CaseFailure(REASON_NO_RESTRAINTS, str(exc)) from exc

    by_chain = found.per_chain or _spread_across_chains(
        found.residues, cleaned, source_chains
    )
    # ...then move them into the merged numbering, the same way the merge
    # moved the coordinates.
    paratope = shift_residues(by_chain, source_chains)

    epitope = epitope_residues(row)
    antigen_surface: List[int] = []
    if not epitope:
        try:
            exposed = pt.accessible_residues(antigen_pdb, venv=venv)
            antigen_surface = exposed.get(ANTIGEN_CHAIN, [])
        except pt.ParatopeUnavailable:
            antigen_surface = []

    try:
        spec = restraint_spec(
            paratope, antigen_active=epitope, antigen_passive=antigen_surface,
            antibody_chain=ANTIBODY_CHAIN, antigen_chain=ANTIGEN_CHAIN,
        )
        tbl = write_ambig_tbl(spec, work_dir / "ambig.tbl", venv=venv)
    except RestraintsUnavailable as exc:
        raise CaseFailure(REASON_NO_RESTRAINTS, str(exc)) from exc

    # Body restraints, only when there was something to merge.
    unambig = None
    if len(source_chains) > 1:
        unambig = body_restraints(antibody_pdb, work_dir / "unambig.tbl",
                                  venv=venv)

    try:
        config = write_config(
            work_dir / "dock.cfg",
            antibody_pdb=antibody_pdb, antigen_pdb=antigen_pdb, ambig_tbl=tbl,
            unambig_tbl=unambig,
            run_dir=work_dir / "run",
            sampling=int(options.get("sampling", 1000)),
            select=int(options.get("select", 200)),
            ncores=int(options.get("ncores", 1)),
        )
    except ConfigInvalid as exc:
        raise CaseFailure(REASON_NO_RESTRAINTS, str(exc)) from exc

    return {
        "case": stem,
        "config": str(config),
        "run_dir": str(work_dir / "run"),
        "paratope_source": found.source,
        # Reported in the numbering the user gave, not the merged numbering
        # HADDOCK3 saw -- otherwise a light-chain residue comes back 1000
        # higher than anything in the input.
        "paratope_residues": ";".join(str(r) for r in found.residues),
        "antibody_source": antibody.source,
        "antigen_source": antigen.source,
    }


def _spread_across_chains(residues, pdb_path, chains) -> Dict[str, List[int]]:
    """Assign declared residue numbers to whichever chains contain them.

    An input column gives bare numbers with no chain, and a paired antibody
    has two. Putting them all on the first chain would drop the light
    chain's paratope, and HADDOCK3 would dock a half-restrained antibody
    without complaining.
    """
    wanted = {int(r) for r in residues}
    found: Dict[str, List[int]] = {}
    with open(pdb_path) as handle:
        for line in handle:
            if not line.startswith(("ATOM", "HETATM")) or len(line) < 27:
                continue
            chain = line[21]
            try:
                number = int(line[22:26])
            except ValueError:
                continue
            if number in wanted:
                bucket = found.setdefault(chain, [])
                if number not in bucket:
                    bucket.append(number)
    if not found:
        # Nothing matched, which usually means the numbering differs. Fall
        # back to the first chain rather than losing the restraints, and let
        # HADDOCK3's own validation complain if the residues do not exist.
        return {chains[0]: sorted(wanted)}
    return {chain: sorted(numbers) for chain, numbers in found.items()}


def dock(case: dict, venv=None) -> dict:
    """Run HADDOCK3 on a prepared case and report the best model."""
    from ln3d_pipeline.config import cluster_settings
    from ln3d_pipeline.connectors.base import run_in_venv

    root = Path(venv or cluster_settings.HADDOCK3_VENV).expanduser()
    config = Path(case["config"])
    finished = run_in_venv(root, ["haddock3", config.name], cwd=str(config.parent))
    output = (finished.stdout or "") + "\n" + (finished.stderr or "")
    if finished.returncode != 0:
        reason = REASON_CNS if "CNS" in output or "cns" in output else REASON_EXCEPTION
        raise CaseFailure(
            reason, f"haddock3 failed on {config.name}: {output.strip()[-600:]}"
        )
    return find_best_model(case["run_dir"])


def append_results_row(results_csv, row: dict) -> None:
    results_csv = Path(results_csv)
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    exists = results_csv.is_file() and results_csv.stat().st_size > 0
    with open(results_csv, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RESULT_FIELDS))
        if not exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in RESULT_FIELDS})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Dock one antibody-antigen case.")
    parser.add_argument("--yaml", required=True)
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--results-csv", required=True)
    parser.add_argument("--sampling", type=int, default=1000)
    parser.add_argument("--select", type=int, default=200)
    parser.add_argument("--ncores", type=int, default=1)
    args = parser.parse_args(argv)

    stem = Path(args.yaml).stem
    try:
        row = row_for_case(stem, args.input_csv)
        case = prepare_case(
            stem, row, args.cache, Path(args.work_dir) / stem,
            sampling=args.sampling, select=args.select, ncores=args.ncores,
        )
        metrics = dock(case)
    except CaseFailure as exc:
        print(f"REASON={exc.reason} {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - becomes a reason code
        print(f"REASON={REASON_EXCEPTION} {type(exc).__name__}: {exc}",
              file=sys.stderr)
        return 1

    row = {**case, **metrics}
    append_results_row(args.results_csv, row)
    print("RESULT=" + json.dumps({k: row.get(k, "") for k in RESULT_FIELDS}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
