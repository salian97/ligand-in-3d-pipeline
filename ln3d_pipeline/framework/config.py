"""
Configuration management for Boltz-2 YAML generation.
Supports loading from JSON/YAML files or programmatic configuration.
"""

import json
import os
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any


@dataclass
class BoltzConfig:
    """
    Configuration for Boltz-2 YAML generation.
    
    Attributes:
        input_csv: Path to input CSV file with protein-ligand pairs
        output_dir: Base directory for output YAML files
        yaml_output_dir: Subdirectory for YAML files (inside output_dir)
        chunk_size: Number of ligands per protein before creating new YAML batch
        cap: Maximum number of files to generate (default: unlimited)
        protein_id_column: CSV column name for protein identifier
        protein_seq_column: CSV column name for protein sequence
        ligand_id_column: CSV column name for ligand identifier
        ligand_smiles_column: CSV column name for ligand SMILES
        ligand_type_column: CSV column naming the ligand's type, one of
            small_molecule/protein/antibody/dna/rna. Decides which Boltz
            entity the ligand becomes; blank is treated as small_molecule.
        ligand_sequence_column: CSV column for a macromolecular ligand's sequence
        ligand_ccd_column: CSV column for a ligand given as a CCD component code
        chain_separator: separator for a sequence column holding several chains,
            e.g. an antibody's heavy and light chains
        pilot_suffix: Suffix for pilot YAML files (first in each chunk)
        regular_suffix: Suffix for regular YAML files (not first in chunk)
        msa_template: Template path for MSA output on cluster (use {pilot_head} placeholder)
        precomputed_msa_dir: Directory of <msa_key>.csv MSA files, keyed by
            sequence (see ln3d_pipeline.framework.msa_handler.msa_key and
            precompute_msas). When set, every protein chain whose MSA already
            exists there -- target or protein ligand, pilot and regular files
            alike -- gets `msa: <precomputed_msa_dir>/<msa_key>.csv` written
            in at generation time, and msa_template/pilot-MSA logic is
            skipped. Chains with no precomputed MSA yet are left without one
            and can be caught up later with
            ln3d_pipeline.framework.patch_msa_references. Takes precedence over
            msa_template on a per-sequence basis, not globally.
        protein_chain_id: Chain ID for protein in YAML (default: "A")
        ligand_chain_id: Chain ID for ligand in YAML (default: "B")
        enable_msa: Whether to include MSA paths in YAML (default: True)
        enable_affinity: Whether to include affinity properties (default: True)
        affinity_binder: Ligand chain ID for affinity calculation
    """
    input_csv: str
    output_dir: str = "output"
    yaml_output_dir: str = "yamls"
    chunk_size: int = 100
    cap: float = float('inf')
    
    # CSV column names (ln3d_pipeline.schema's canonical headings; the driver
    # passes these explicitly, so these defaults only matter to direct users
    # of the framework)
    protein_id_column: str = "Target ID"
    protein_seq_column: str = "Target Sequence"
    ligand_id_column: str = "Ligand ID"
    ligand_smiles_column: str = "Ligand SMILES"

    # How a row says what kind of ligand it describes, and the columns the
    # non-SMILES representations live in. ligand_type_column decides which
    # Boltz entity a row becomes; when it is blank the row is treated as a
    # small molecule, which is what every row was before these existed.
    ligand_type_column: str = "Ligand Type"
    ligand_sequence_column: str = "Ligand Sequence"
    ligand_ccd_column: str = "Ligand CCD"
    
    #: A sequence column may hold several chains separated by this, e.g. an
    #: antibody's heavy and light chains. Chosen because it appears in no
    #: amino acid or nucleotide alphabet.
    chain_separator: str = "|"

    # File naming
    pilot_suffix: str = "_P.yaml"
    regular_suffix: str = ".yaml"
    
    # MSA configuration
    msa_template: Optional[str] = None
    precomputed_msa_dir: Optional[str] = None
    #: Whether to write the YAML files themselves, or only record in
    #: case_manifest.csv what each one would have been. False is for a run
    #: whose batches rebuild their own inputs at run time
    #: (ln3d_pipeline.materialize); everything else Stage A produces --
    #: the manifest, subdirectory_key.csv, protein_chains.csv -- is written
    #: either way, because the rest of the pipeline is built on those.
    write_yaml_files: bool = True
    
    # YAML structure
    protein_chain_id: str = "A"
    ligand_chain_id: str = "B"
    enable_msa: bool = True
    enable_affinity: bool = True
    affinity_binder: str = "B"
    
    # Logging
    verbose: bool = True
    progress_interval: int = 100
    
    @classmethod
    def from_json(cls, filepath: str) -> 'BoltzConfig':
        """Load configuration from JSON file."""
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        return cls(**config_dict)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'BoltzConfig':
        """Create configuration from dictionary."""
        return cls(**config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return asdict(self)
    
    def to_json(self, filepath: str) -> None:
        """Save configuration to JSON file."""
        os.makedirs(os.path.dirname(filepath) or '.', exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def get_full_yaml_output_path(self) -> str:
        """Get full path to YAML output directory."""
        return os.path.join(self.output_dir, self.yaml_output_dir)
    
    def get_key_file_path(self) -> str:
        """Get path to subdirectory key CSV file."""
        return os.path.join(self.output_dir, 'subdirectory_key.csv')

    def get_protein_chains_file_path(self) -> str:
        """Path to the manifest of every protein chain written, by sequence.

        subdirectory_key.csv records one target per subdirectory, which was
        enough while every case had exactly one protein. A case may now carry
        a protein ligand as well, so the chains that need an MSA are listed
        here instead of being rediscovered by reading back every YAML.
        """
        return os.path.join(self.output_dir, 'protein_chains.csv')

    def get_case_manifest_path(self) -> str:
        """Path to the record of which case goes in which batch.

        Every case's filename carries a running count of the files written
        before it (`global_file_count` in generate_all_yamls), so a case's
        name is a function of the whole run's ordering, not of its own row.
        Nothing can therefore regenerate one batch's YAMLs in isolation by
        re-deriving their names -- which is exactly what a run that
        materialises its inputs per batch, rather than all at once, needs to
        do.

        So the ordering is written down once, here, at the moment it is
        decided. The file is small: one line per case, no sequences.
        """
        return os.path.join(self.output_dir, 'case_manifest.csv')
