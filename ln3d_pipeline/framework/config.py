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
        pilot_suffix: Suffix for pilot YAML files (first in each chunk)
        regular_suffix: Suffix for regular YAML files (not first in chunk)
        msa_template: Template path for MSA output on cluster (use {pilot_head} placeholder)
        precomputed_msa_dir: Directory of <target_id>.csv MSA files (see
            ln3d_pipeline.framework.precompute_msas). When set, every YAML for a
            protein whose MSA already exists there (pilot and regular files
            alike) gets `msa: <precomputed_msa_dir>/<target_id>.csv` written
            in at generation time, and msa_template/pilot-MSA logic is
            skipped for that protein. Proteins with no precomputed MSA yet
            fall back to the existing msa_template behavior (or no msa: at
            all) and can be caught up later with
            ln3d_pipeline.framework.patch_msa_references. Takes precedence over
            msa_template on a per-protein basis, not globally.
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
    
    # File naming
    pilot_suffix: str = "_P.yaml"
    regular_suffix: str = ".yaml"
    
    # MSA configuration
    msa_template: Optional[str] = None
    precomputed_msa_dir: Optional[str] = None
    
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
