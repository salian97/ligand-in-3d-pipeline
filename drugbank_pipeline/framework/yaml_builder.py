"""
YAML structure builder for Boltz-2 input files.
Constructs proper YAML structures for protein-ligand complexes.
"""

from typing import Dict, Any, Optional, List


class YAMLBuilder:
    """
    Builds YAML structures for Boltz-2 calculations.
    """
    
    @staticmethod
    def build_protein_entry(sequence: str, chain_id: str = "A", 
                           msa_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Build protein sequence entry for YAML.
        
        Args:
            sequence: Protein sequence
            chain_id: Chain identifier (default: "A")
            msa_path: Optional path to MSA file
            
        Returns:
            Dictionary representing protein entry
        """
        entry = {"id": chain_id, "sequence": sequence}
        if msa_path:
            entry["msa"] = msa_path
        return entry
    
    @staticmethod
    def build_ligand_entry(smiles: str, chain_id: str = "B") -> Dict[str, Any]:
        """
        Build ligand SMILES entry for YAML.
        
        Args:
            smiles: SMILES string for ligand
            chain_id: Chain identifier (default: "B")
            
        Returns:
            Dictionary representing ligand entry
        """
        return {"id": chain_id, "smiles": smiles}
    
    @staticmethod
    def build_sequences(protein_entry: Dict[str, Any], 
                       ligand_entry: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Build sequences section of YAML.
        
        Args:
            protein_entry: Protein dictionary
            ligand_entry: Ligand dictionary
            
        Returns:
            List of sequence dictionaries
        """
        return [
            {"protein": protein_entry},
            {"ligand": ligand_entry}
        ]
    
    @staticmethod
    def build_properties(affinity_binder: str = "B") -> List[Dict[str, Any]]:
        """
        Build properties section of YAML (affinity).
        
        Args:
            affinity_binder: Chain ID for binding partner
            
        Returns:
            List of property dictionaries
        """
        return [{"affinity": {"binder": affinity_binder}}]
    
    @staticmethod
    def build_yaml_structure(
        protein_sequence: str,
        ligand_smiles: str,
        protein_chain_id: str = "A",
        ligand_chain_id: str = "B",
        msa_path: Optional[str] = None,
        include_affinity: bool = True
    ) -> Dict[str, Any]:
        """
        Build complete YAML structure for Boltz-2 calculation.
        
        Args:
            protein_sequence: Protein amino acid sequence
            ligand_smiles: Ligand SMILES string
            protein_chain_id: Protein chain identifier
            ligand_chain_id: Ligand chain identifier
            msa_path: Optional path to MSA file
            include_affinity: Whether to include affinity properties
            
        Returns:
            Complete YAML structure dictionary
        """
        protein = YAMLBuilder.build_protein_entry(protein_sequence, protein_chain_id, msa_path)
        ligand = YAMLBuilder.build_ligand_entry(ligand_smiles, ligand_chain_id)
        
        yaml_data = {
            "sequences": YAMLBuilder.build_sequences(protein, ligand)
        }
        
        if include_affinity:
            yaml_data["properties"] = YAMLBuilder.build_properties(ligand_chain_id)
        
        return yaml_data
