"""
Stage A driver: filter the input CSV and generate Boltz-2 YAML inputs.

Invoked by slurm/stage_a_generate_yamls.sh as:
    python -m drugbank_pipeline.generate_yamls --run-dir <RUN_DIR> --input-csv <csv>

Runs as a CPU-only compute job (no GPU, no MSA computation — MSAs are
patched in afterward by drugbank_pipeline.framework.precompute_msas /
patch_msa_references, run separately from the login node since compute
nodes have no internet). On success, writes <RUN_DIR>/stage_a.SUCCESS so
bin/submit_pipeline.sh (which submits this stage with `sbatch --wait`) knows
it's safe to proceed to MSA precompute.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

from drugbank_pipeline.framework.config import BoltzConfig
from drugbank_pipeline.framework.yaml_generator import BoltzYAMLGenerator

from config.cluster_settings import MAX_PROTEIN_LENGTH, RUN_LEDGER_PATH
from drugbank_pipeline.filtering import apply_filters, write_filtered_out_report
from drugbank_pipeline.run_ledger import RunLedger
from drugbank_pipeline.schema import (
    DRUG_SMILES_COLUMN,
    DRUGBANK_ID_COLUMN,
    PROTEIN_SEQUENCE_COLUMN,
    UNIPROT_ID_COLUMN,
)


def run(run_dir: Path, input_csv: Path) -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    local_csv = run_dir / "input.csv"
    if Path(input_csv).resolve() != local_csv.resolve():
        shutil.copyfile(input_csv, local_csv)

    config = BoltzConfig(
        input_csv=str(local_csv),
        output_dir=str(run_dir),
        yaml_output_dir="yamls",
        protein_id_column=UNIPROT_ID_COLUMN,
        protein_seq_column=PROTEIN_SEQUENCE_COLUMN,
        ligand_id_column=DRUGBANK_ID_COLUMN,
        ligand_smiles_column=DRUG_SMILES_COLUMN,
        enable_msa=False,  # MSAs are patched in later by patch_msa_references.py
        verbose=True,
    )

    run_ledger = RunLedger(RUN_LEDGER_PATH)

    generator = BoltzYAMLGenerator(config).load_data().filter_data()
    apply_filters(
        generator.data_processor,
        max_protein_length=MAX_PROTEIN_LENGTH,
        run_ledger=run_ledger,
    )
    write_filtered_out_report(generator.data_processor, run_dir / "filtered_out.csv")

    stats = generator.generate()
    stats["n_filtered_out"] = len(generator.data_processor.dropped_log)

    (run_dir / "stage_a_stats.json").write_text(json.dumps(stats, indent=2, default=str))
    (run_dir / "stage_a.SUCCESS").touch()
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--input-csv", required=True, type=Path)
    args = parser.parse_args()

    stats = run(args.run_dir, args.input_csv)
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    sys.exit(main())
