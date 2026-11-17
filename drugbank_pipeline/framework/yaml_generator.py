"""
Main YAML generator for Boltz-2 input files.
Orchestrates the generation of YAML files from protein-ligand pair CSV files.
"""

import os
import pandas as pd
import yaml
from typing import List, Dict, Any, Optional

from .config import BoltzConfig
from .data_processor import DataProcessor
from .yaml_builder import YAMLBuilder
from .msa_handler import MSAHandler


class BoltzYAMLGenerator:
    """
    Generates Boltz-2 input YAML files from protein-ligand pair CSV data.
    
    Supports chunking (pilot files with MSA generation), output organization,
    and flexible configuration.
    """
    
    def __init__(self, config: BoltzConfig):
        """
        Initialize YAML generator.
        
        Args:
            config: BoltzConfig instance with generation parameters
        """
        self.config = config
        self.data_processor = None
        self.generated_files: List[str] = []
        self.subdirectory_key: List[Dict[str, Any]] = []
        
        # Validate MSA template if provided
        if config.msa_template and not MSAHandler.validate_template(config.msa_template):
            raise ValueError(
                f"MSA template must contain '{{pilot_head}}' placeholder: "
                f"{config.msa_template}"
            )
    
    def load_data(self) -> 'BoltzYAMLGenerator':
        """
        Load protein-ligand pair data from CSV.
        
        Returns:
            Self for method chaining
        """
        required_columns = [
            self.config.protein_id_column,
            self.config.protein_seq_column,
            self.config.ligand_id_column,
            self.config.ligand_smiles_column,
        ]
        
        self.data_processor = DataProcessor(
            self.config.input_csv,
            required_columns
        )
        
        if self.config.verbose:
            print(f"Loaded {len(self.data_processor)} protein-ligand pairs from CSV")
        
        return self
    
    def filter_data(self, column_filters: Optional[dict] = None) -> 'BoltzYAMLGenerator':
        """
        Filter loaded data.
        
        Args:
            column_filters: Dict mapping column names to values
            
        Returns:
            Self for method chaining
        """
        if not self.data_processor:
            raise RuntimeError("Must call load_data() first")
        
        if column_filters:
            self.data_processor.filter_rows(column_filters)
        
        # Always remove invalid rows
        self.data_processor.remove_invalid_rows()
        
        if self.config.verbose:
            print(f"After filtering: {len(self.data_processor)} rows remain")
        
        return self
    
    def generate(self) -> Dict[str, Any]:
        """
        Generate YAML files from protein-ligand pairs.
        
        Returns:
            Statistics dictionary with generation results
        """
        if not self.data_processor:
            raise RuntimeError("Must call load_data() first")
        
        # Ensure output directories exist
        yaml_output_dir = self.config.get_full_yaml_output_path()
        os.makedirs(yaml_output_dir, exist_ok=True)
        
        df = self.data_processor.get_data()
        global_file_count = 0
        folder_counter = 0
        padding_width = len(str(len(df)))
        proteins_with_precomputed_msa = 0
        proteins_without_precomputed_msa = 0

        if self.config.verbose:
            print(f"Generating Boltz YAML files...")

        # Group by protein ID
        for uniprot_id, group in self.data_processor.get_grouped_data(
            self.config.protein_id_column
        ):
            if global_file_count >= self.config.cap:
                break

            # A precomputed MSA covers every file for this protein (pilot and
            # regular alike), unlike msa_template's pilot-generates/others-reference
            # scheme, since the MSA is already fully computed before generation.
            precomputed_msa_path = None
            if self.config.precomputed_msa_dir:
                candidate = os.path.join(self.config.precomputed_msa_dir, f"{uniprot_id}.csv")
                if os.path.isfile(candidate):
                    precomputed_msa_path = candidate
                    proteins_with_precomputed_msa += 1
                else:
                    proteins_without_precomputed_msa += 1

            num_ligands = len(group)
            
            # Process ligands in chunks
            for chunk_start in range(0, num_ligands, self.config.chunk_size):
                if global_file_count >= self.config.cap:
                    break
                
                # Create subdirectory
                folder_name = str(folder_counter).zfill(padding_width)
                current_save_dir = os.path.join(yaml_output_dir, folder_name)
                os.makedirs(current_save_dir, exist_ok=True)
                
                # Record subdirectory mapping
                self.subdirectory_key.append({
                    'subdir_code': folder_name,
                    'uniprot_id': uniprot_id
                })
                
                chunk_end = min(chunk_start + self.config.chunk_size, num_ligands)
                chunk_slice = group.iloc[chunk_start:chunk_end]
                
                is_first_in_chunk = True
                pilot_head = ""
                
                # Generate YAML for each protein-ligand pair
                for _, row in chunk_slice.iterrows():
                    if global_file_count >= self.config.cap:
                        break
                    
                    # Extract data from row
                    protein_seq = row[self.config.protein_seq_column]
                    ligand_id = row[self.config.ligand_id_column]
                    ligand_smiles = row[self.config.ligand_smiles_column]
                    
                    # Construct filename
                    file_id = str(global_file_count).zfill(padding_width)
                    suffix = self.config.pilot_suffix if is_first_in_chunk else self.config.regular_suffix
                    filename = f"{file_id}_{ligand_id}_{uniprot_id}{suffix}"
                    
                    if is_first_in_chunk:
                        pilot_head = os.path.splitext(filename)[0]
                    
                    # Get MSA path: a precomputed MSA (if available for this
                    # protein) applies to every file, pilot included; otherwise
                    # fall back to the pilot-generates/regular-references scheme.
                    msa_path = None
                    if self.config.enable_msa:
                        if precomputed_msa_path:
                            msa_path = precomputed_msa_path
                        else:
                            msa_path = MSAHandler.get_msa_path(
                                self.config.msa_template,
                                pilot_head,
                                is_pilot=is_first_in_chunk
                            )
                    
                    # Build YAML structure
                    yaml_data = YAMLBuilder.build_yaml_structure(
                        protein_sequence=protein_seq,
                        ligand_smiles=ligand_smiles,
                        protein_chain_id=self.config.protein_chain_id,
                        ligand_chain_id=self.config.ligand_chain_id,
                        msa_path=msa_path,
                        include_affinity=self.config.enable_affinity
                    )
                    
                    # Write YAML file
                    file_path = os.path.join(current_save_dir, filename)
                    with open(file_path, 'w') as f:
                        yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)
                    
                    self.generated_files.append(file_path)
                    
                    is_first_in_chunk = False
                    global_file_count += 1
                    
                    if self.config.verbose and global_file_count % self.config.progress_interval == 0:
                        print(f"Progress: {global_file_count} files generated.")
                
                folder_counter += 1
        
        # Save subdirectory key
        key_df = pd.DataFrame(self.subdirectory_key)
        key_path = self.config.get_key_file_path()
        key_df.to_csv(key_path, index=False)
        
        stats = {
            'total_files': global_file_count,
            'total_folders': folder_counter,
            'output_dir': yaml_output_dir,
            'key_file': key_path,
        }
        if self.config.precomputed_msa_dir:
            stats['proteins_with_precomputed_msa'] = proteins_with_precomputed_msa
            stats['proteins_without_precomputed_msa'] = proteins_without_precomputed_msa

        if self.config.verbose:
            print(f"\nSuccess: {global_file_count} YAMLs written across {folder_counter} folders.")
            if self.config.precomputed_msa_dir:
                print(
                    f"Precomputed MSAs: {proteins_with_precomputed_msa} proteins covered, "
                    f"{proteins_without_precomputed_msa} not yet computed "
                    f"(run precompute_msas.py + patch_msa_references.py for those)."
                )
            print(f"Key file: {key_path}")
        
        return stats
    
    def get_generated_files(self) -> List[str]:
        """Get list of generated file paths."""
        return self.generated_files.copy()
    
    def get_subdirectory_key(self) -> pd.DataFrame:
        """Get subdirectory key as DataFrame."""
        return pd.DataFrame(self.subdirectory_key)
