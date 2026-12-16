"""
Stage A driver: read the input database, filter it, and generate Boltz-2 YAML inputs.

Invoked by slurm/stage_a_generate_yamls.sh as:
    python -m ln3d_pipeline.generate_yamls --run-dir <RUN_DIR> --input-db <file>

The input database may be CSV, TSV, JSON, XML or Excel; ln3d_pipeline.parsers
normalises whichever it is into the canonical <RUN_DIR>/input.csv that every
later stage reads.

Runs as a CPU-only compute job (no GPU, no MSA computation — MSAs are
patched in afterward by ln3d_pipeline.framework.precompute_msas /
patch_msa_references, run separately from the login node since compute
nodes have no internet). On success, writes <RUN_DIR>/stage_a.SUCCESS so
bin/submit_pipeline.sh (which submits this stage with `sbatch --wait`) knows
it's safe to proceed to MSA precompute.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from ln3d_pipeline.framework.config import BoltzConfig
from ln3d_pipeline.framework.yaml_generator import BoltzYAMLGenerator

from ln3d_pipeline.config import cluster_settings, sources
from ln3d_pipeline import conformers
from ln3d_pipeline.filtering import (
    apply_filters,
    fill_smiles_from_inchi,
    write_filtered_out_report,
)
from ln3d_pipeline.parsers import load_source, order_columns
from ln3d_pipeline.run_ledger import RunLedger
from ln3d_pipeline.schema import (
    LIGAND_CCD_COLUMN,
    LIGAND_ID_COLUMN,
    LIGAND_SEQUENCE_COLUMN,
    LIGAND_SMILES_COLUMN,
    LIGAND_TYPE_COLUMN,
    TARGET_ID_COLUMN,
    TARGET_SEQUENCE_COLUMN,
    resolve_ligand_type,
)


def run(
    run_dir: Path,
    input_db,
    *,
    sql_query: Optional[str] = None,
    generate_conformers: Optional[bool] = None,
) -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Before anything else, so that a run which fails here still says how
    # it was configured -- which is when that question is asked. Written
    # as a usable config file rather than a log line, so the answer to
    # "what did this run use" is also the way to run it again: see
    # sources.write_record.
    sources.write_record(
        run_dir / sources.RUN_RECORD_FILENAME, title=run_dir.name)

    # The one place a source database is read. load_source reads a file by
    # suffix or runs sql_query against a database, then folds the headings to
    # the canonical schema -- so everything downstream (filtering, YAML
    # generation, the final results join) reads one spelling from one shape,
    # and none of it knows or cares whether the input was XML or MySQL.
    frame = load_source(input_db, query=sql_query)

    # An InChI is a representation the schema accepts but Boltz cannot read,
    # so convert it once, here, rather than teaching the YAML generator
    # chemistry.
    frame, n_from_inchi, n_bad_inchi = fill_smiles_from_inchi(frame)

    # Write the routing decision into input.csv rather than leaving it
    # implicit. A row that declares its type keeps it, normalised to the
    # canonical spelling; a row that does not gets the type inferred from
    # whichever representation it carries, and "" when even that is
    # impossible -- which the representation filter then reports.
    resolved = [resolve_ligand_type(row) for row in frame.to_dict("records")]
    frame[LIGAND_TYPE_COLUMN] = [t.value if t is not None else "" for t in resolved]
    frame = order_columns(frame)

    local_csv = run_dir / "input.csv"
    frame.to_csv(local_csv, index=False)

    config = BoltzConfig(
        input_csv=str(local_csv),
        output_dir=str(run_dir),
        yaml_output_dir="yamls",
        protein_id_column=TARGET_ID_COLUMN,
        protein_seq_column=TARGET_SEQUENCE_COLUMN,
        ligand_id_column=LIGAND_ID_COLUMN,
        ligand_smiles_column=LIGAND_SMILES_COLUMN,
        ligand_type_column=LIGAND_TYPE_COLUMN,
        ligand_sequence_column=LIGAND_SEQUENCE_COLUMN,
        ligand_ccd_column=LIGAND_CCD_COLUMN,
        enable_msa=False,  # MSAs are patched in later by patch_msa_references.py
        # A run whose batches rebuild their own inputs records the plan here
        # and writes no YAML. Every case is still built and validated, so a
        # row that cannot produce one is still reported now rather than
        # inside a farm job hours later.
        write_yaml_files=not cluster_settings.MATERIALIZE_INPUTS,
        verbose=True,
    )

    run_ledger = RunLedger(cluster_settings.RUN_LEDGER_PATH)

    generator = BoltzYAMLGenerator(config).load_data().filter_data()
    apply_filters(
        generator.data_processor,
        max_protein_length=cluster_settings.MAX_PROTEIN_LENGTH,
        run_ledger=run_ledger,
    )
    write_filtered_out_report(generator.data_processor, run_dir / "filtered_out.csv")

    stats = generator.generate()
    stats["n_filtered_out"] = len(generator.data_processor.dropped_log)
    stats["n_smiles_from_inchi"] = n_from_inchi
    stats["n_unreadable_inchi"] = n_bad_inchi
    stats["ligand_types"] = {
        t.value: sum(1 for r in resolved if r is t) for t in {r for r in resolved if r}
    }

    # Free-ligand conformer ensembles (paper section 2.3). Driven off the
    # *filtered* frame, so effort goes only to ligands this run is actually
    # modelling, and once per unique ligand rather than once per pair -- the
    # historical run's 18,932 pairs carry only 2,171 distinct ligands.
    want_conformers = (
        cluster_settings.GENERATE_CONFORMERS
        if generate_conformers is None
        else generate_conformers
    )
    if want_conformers:
        ligands = conformers.small_molecule_ligands(generator.data_processor.get_data())
        conformer_results = conformers.generate_all(
            ligands,
            run_dir / "consolidated" / "sdf",
            n_conformers=cluster_settings.N_CONFORMERS,
            seed=cluster_settings.CONFORMER_SEED,
        )
        conformers.write_report(conformer_results, run_dir / "conformers.csv")
        stats["conformers"] = conformers.summarize(conformer_results)

    (run_dir / "stage_a_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    (run_dir / "stage_a.SUCCESS").touch()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    # --input-csv is the name this flag had while CSV was the only format it
    # accepted; kept working so existing command lines and job scripts do not
    # break, but --input-db is what it means.
    # Deliberately str, not Path: this also accepts a database connection
    # string, and pathlib collapses the "//" in one -- turning
    # mysql+pymysql://host/db into mysql+pymysql:/host/db with no error.
    parser.add_argument(
        "--input-db", "--input-csv", required=True, dest="input_db",
        help="Ligand/target database: a .csv/.tsv/.json/.xml/.xlsx file, or a "
             "connection string such as mysql+pymysql://user@host/dbname",
    )
    parser.add_argument(
        "--sql-query", type=Path, default=None,
        help="File holding the SELECT to run, when --input-db is a connection "
             "string (see examples/sql/extract_drugbank.sql)",
    )
    parser.add_argument(
        "--no-conformers", dest="generate_conformers", action="store_false", default=None,
        help="Skip free-ligand conformer generation (see GENERATE_CONFORMERS)",
    )
    args = parser.parse_args()

    query = None
    if args.sql_query is not None:
        if not args.sql_query.is_file():
            parser.error(f"--sql-query file not found: {args.sql_query}")
        query = args.sql_query.read_text()

    stats = run(
        args.run_dir, args.input_db,
        sql_query=query, generate_conformers=args.generate_conformers,
    )
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    sys.exit(main())
