"""
Stage A driver: filter the input CSV and generate Boltz-2 YAML inputs.

Invoked by slurm/stage_a_generate_yamls.sh as:
    python -m ln3d_pipeline.generate_yamls --run-dir <RUN_DIR> --input-csv <csv>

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

import pandas as pd

from ln3d_pipeline.framework.config import BoltzConfig
from ln3d_pipeline.framework.yaml_generator import BoltzYAMLGenerator

from config.cluster_settings import MAX_PROTEIN_LENGTH, RUN_LEDGER_PATH
from ln3d_pipeline.filtering import apply_filters, write_filtered_out_report
from ln3d_pipeline.run_ledger import RunLedger
from ln3d_pipeline.schema import (
    LIGAND_SMILES_COLUMN,
    LIGAND_ID_COLUMN,
    TARGET_SEQUENCE_COLUMN,
    TARGET_ID_COLUMN,
    canonicalize_headings,
)


def run(run_dir: Path, input_csv: Path) -> dict:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Normalise the headings once, here, so everything downstream -- filtering,
    # YAML generation, the final results join -- reads one canonical spelling.
    # A file written for the earlier DrugBank-specific pipeline, or with
    # underscores instead of spaces, is accepted and rewritten; headings we do
    # not recognise are carried through untouched as source metadata.
    # (Phase 4 replaces this read with a format-dispatching loader; the rest of
    # the pipeline will not need to change when it does.)
    frame = pd.read_csv(input_csv)
    frame = frame.rename(columns=canonicalize_headings(frame.columns))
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
