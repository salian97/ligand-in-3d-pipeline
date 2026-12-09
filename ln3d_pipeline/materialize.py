"""
Rebuild one batch's YAML inputs, at the moment that batch runs.

**Why this exists.** Stage A generating every case's YAML up front costs one
inode per case for the whole life of the run. At 400,000 cases that is
400,000 files sitting on `/scratch` — against a million-file quota that also
has to hold the MSA cache and the predicted structures — for hours, nearly
all of them waiting their turn. The files are not the problem; the fact that
they all exist *simultaneously* is.

So Stage A records the decision and a farm job rebuilds the consequence:
`case_manifest.csv` says which case belongs to which batch and which
`input.csv` row it came from, and this module turns that back into YAML for
one batch, immediately before `boltz predict` reads it.

**Into `$SLURM_TMPDIR`, not scratch.** A job's node-local storage is not on
the shared filesystem at all, so a materialised batch never counts against
the inode quota — not "created and then deleted", but never counted. It also
disappears when the job ends, whether the job succeeded, failed or was
killed, which is the cleanup problem solved by not having one. Nothing is
lost either way: the manifest can rebuild any batch at any time.

**This removes a stage rather than adding one.** Stage A generates with
`enable_msa=False`, because MSAs do not exist yet when it runs, and
`patch_msa_references` then rewrites every YAML afterwards to insert them.
Generating here instead means the cache is already populated, so the correct
`msa:` path is written the first time and there is nothing to patch.

Usage, from a farm job:

    python3 .../ln3d_pipeline/materialize.py \\
        --run-dir /path/to/run --subdir 000007 --dest "$SLURM_TMPDIR/yamls"

It prints the directory `boltz predict` should be pointed at.
"""

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import yaml as pyyaml

try:  # as a module, the normal case
    from ln3d_pipeline.framework.config import BoltzConfig
    from ln3d_pipeline.framework.msa_handler import precomputed_msa_path
    from ln3d_pipeline.framework.yaml_generator import BoltzYAMLGenerator
except ImportError:  # as a script -- see consolidate_case_result.py's docstring
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ln3d_pipeline.framework.config import BoltzConfig
    from ln3d_pipeline.framework.msa_handler import precomputed_msa_path
    from ln3d_pipeline.framework.yaml_generator import BoltzYAMLGenerator

#: Raised rather than returning an empty batch. A batch that silently
#: materialises nothing would be reported by the runner as "boltz produced no
#: output", which blames the wrong stage and sends the case through the retry
#: loop three more times to fail identically.
class MaterializeError(RuntimeError):
    """A batch's inputs could not be rebuilt."""


MANIFEST_NAME = "case_manifest.csv"
INPUT_NAME = "input.csv"
MSA_CACHE_NAME = "msa_cache"


def read_manifest(run_dir, subdir_code: str) -> List[Dict[str, str]]:
    """Every case in one batch, in the order Stage A wrote them."""
    path = Path(run_dir) / MANIFEST_NAME
    if not path.is_file():
        raise MaterializeError(
            f"{path} not found. It is written by Stage A; a run that predates "
            f"it has its YAMLs on disk already and needs no materialisation."
        )
    wanted = str(subdir_code)
    with open(path, newline="") as handle:
        entries = [row for row in csv.DictReader(handle)
                   if row.get("subdir_code") == wanted]
    if not entries:
        raise MaterializeError(f"{path} lists no cases for subdirectory {wanted!r}")
    return entries


def read_rows(run_dir, indices: Iterable[int]) -> Dict[int, Dict[str, str]]:
    """The named rows of `input.csv`, by position.

    Streamed and filtered rather than loaded into a DataFrame: a batch needs
    a hundred rows, and a 400,000-row run would otherwise hold the entire
    input in memory once per concurrent batch to read them.
    """
    wanted = set(int(i) for i in indices)
    path = Path(run_dir) / INPUT_NAME
    if not path.is_file():
        raise MaterializeError(f"{path} not found; it is Stage A's canonical input")
    found: Dict[int, Dict[str, str]] = {}
    with open(path, newline="") as handle:
        for position, row in enumerate(csv.DictReader(handle)):
            if position in wanted:
                found[position] = row
                if len(found) == len(wanted):
                    break
    missing = sorted(wanted - set(found))
    if missing:
        raise MaterializeError(
            f"{path} has no row at position(s) {missing}; the manifest and the "
            f"input disagree, which means one of them was replaced after the "
            f"run started"
        )
    return found


def build_config(run_dir, msa_dir=None) -> BoltzConfig:
    """The same configuration Stage A generated with, bar the MSAs.

    `enable_msa=True` here against Stage A's False, and that difference is
    the point: by the time a farm job runs, the cache exists, so the real
    path is written directly instead of being patched in afterwards.
    """
    from ln3d_pipeline.schema import (
        LIGAND_CCD_COLUMN,
        LIGAND_ID_COLUMN,
        LIGAND_SEQUENCE_COLUMN,
        LIGAND_SMILES_COLUMN,
        LIGAND_TYPE_COLUMN,
        TARGET_ID_COLUMN,
        TARGET_SEQUENCE_COLUMN,
    )

    run_dir = Path(run_dir)
    if msa_dir is None:
        msa_dir = run_dir / MSA_CACHE_NAME
    return BoltzConfig(
        input_csv=str(run_dir / INPUT_NAME),
        output_dir=str(run_dir),
        yaml_output_dir="yamls",
        protein_id_column=TARGET_ID_COLUMN,
        protein_seq_column=TARGET_SEQUENCE_COLUMN,
        ligand_id_column=LIGAND_ID_COLUMN,
        ligand_smiles_column=LIGAND_SMILES_COLUMN,
        ligand_type_column=LIGAND_TYPE_COLUMN,
        ligand_sequence_column=LIGAND_SEQUENCE_COLUMN,
        ligand_ccd_column=LIGAND_CCD_COLUMN,
        enable_msa=True,
        precomputed_msa_dir=str(msa_dir),
        verbose=False,
    )


def case_stems(run_dir, subdir_code: str) -> List[str]:
    """The names of every case in one batch, without building anything.

    Stage C needs this to work out what a failed batch still owes, which it
    used to learn by listing the directory -- an answer that is simply empty
    when the YAMLs have not been written yet.
    """
    return [entry["case_stem"] for entry in read_manifest(run_dir, subdir_code)]


def materialize_subdir(run_dir, subdir_code: str, destination,
                       msa_dir=None, only_stems=None) -> Path:
    """Write one batch's YAMLs under `destination/<subdir_code>/`.

    Returns the directory to hand to `boltz predict`. The subdirectory level
    is kept because the batch is run per *directory* -- one invocation
    amortises the checkpoint load across every case in it -- and because
    `boltz` names its output tree after that directory's name, which
    consolidation then looks for.

    `only_stems` restricts the rebuild to named cases, and Stage C's retry
    rounds depend on it completely. Re-running a case that already
    consolidated is not merely wasteful: consolidation deleted its affinity
    JSON and pre_affinity npz but kept predictions/<stem>/, so boltz skips
    its structure, re-runs its affinity, opens the deleted npz and takes the
    entire batch down with it -- every round, until max_rounds, carrying off
    the cases that genuinely still needed running. That is the failure
    orchestrate.materialize_retry_subdir exists to prevent, and rebuilding a
    whole batch underneath it would reintroduce it.
    """
    run_dir = Path(run_dir)
    entries = read_manifest(run_dir, subdir_code)
    if only_stems is not None:
        wanted = set(only_stems)
        entries = [entry for entry in entries if entry["case_stem"] in wanted]
        if not entries:
            raise MaterializeError(
                f"none of the {len(wanted)} requested case(s) are in "
                f"subdirectory {subdir_code!r}"
            )
    rows = read_rows(run_dir, (entry["row_index"] for entry in entries))

    config = build_config(run_dir, msa_dir=msa_dir)
    generator = BoltzYAMLGenerator(config)
    cache = Path(config.precomputed_msa_dir)

    out_dir = Path(destination) / str(subdir_code)
    out_dir.mkdir(parents=True, exist_ok=True)

    # The cache may be a container. Boltz reads an MSA from a path, so this
    # batch's are written out beside its YAMLs -- on the same node-local
    # storage, extracted on demand as each case asks for one, and gone with
    # the job. A batch needs its own handful, never the whole cache.
    from ln3d_pipeline import msa_store

    container = msa_store.find_container(run_dir)
    container_kind = msa_store.kind_of(container) if container else None
    local_msa_dir = out_dir.parent / "msa"

    def msa_lookup(sequence: str) -> Optional[str]:
        """Only the precomputed branch of the generator's own lookup.

        The pilot/template scheme it also implements does not apply: that
        exists for runs with no cache, where one case per chunk computes an
        MSA the rest reference, and those runs do not reach this module.
        """
        from ln3d_pipeline.framework.msa_handler import msa_key

        candidate = precomputed_msa_path(str(cache), sequence)
        if os.path.isfile(candidate):
            return candidate
        if container is None:
            return None
        key = msa_key(sequence)
        local = local_msa_dir / f"{key}.csv"
        if local.is_file():
            return str(local)  # another case in this batch already pulled it
        found = msa_store.extract(container, container_kind, [key], local_msa_dir)
        return str(found[key]) if key in found else None

    for entry in entries:
        row = rows[int(entry["row_index"])]
        try:
            case = generator._build_case(row, msa_lookup)
        except (KeyError, ValueError) as exc:
            # One unbuildable case must not cost the batch its other 99.
            # Stage A already filtered the inputs, so reaching here means the
            # input changed underneath the run -- worth reporting loudly,
            # worth not dying over.
            sys.stderr.write(
                f"materialize: skipping {entry['case_stem']}: {exc}\n"
            )
            continue
        target = out_dir / f"{entry['case_stem']}.yaml"
        with open(target, "w") as handle:
            pyyaml.dump(case, handle, default_flow_style=False, sort_keys=False)

    written = sorted(out_dir.glob("*.yaml"))
    if not written:
        raise MaterializeError(
            f"no YAML could be built for subdirectory {subdir_code!r}; "
            f"{len(entries)} case(s) were expected"
        )
    return out_dir


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-dir", required=True, help="The run directory, holding input.csv and case_manifest.csv")
    parser.add_argument("--subdir", required=True, help="Which batch to rebuild (a subdir_code from case_manifest.csv)")
    parser.add_argument("--dest", required=True, help="Where to write it; use $SLURM_TMPDIR so it never touches the shared filesystem")
    parser.add_argument("--msa-dir", default=None, help="MSA cache (default: <run-dir>/msa_cache)")
    parser.add_argument("--only-stems", default=None, help="Comma-separated case stems to rebuild; omit for the whole batch")
    args = parser.parse_args(argv)

    only = None
    if args.only_stems:
        only = [s.strip() for s in args.only_stems.split(",") if s.strip()]

    try:
        out_dir = materialize_subdir(
            args.run_dir, args.subdir, args.dest, msa_dir=args.msa_dir,
            only_stems=only,
        )
    except MaterializeError as exc:
        sys.stderr.write(f"materialize: {exc}\n")
        return 1
    print(out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
