#!/usr/bin/env python3
"""
Quick verification that the Boltz-2 Framework can be imported and basic functions work.
"""

import sys
import os

# Add framework to path
framework_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(framework_path))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    try:
        from drugbank_pipeline.framework import BoltzConfig, BoltzYAMLGenerator, DataProcessor
        print("✓ Core classes imported successfully")
        
        from drugbank_pipeline.framework.yaml_builder import YAMLBuilder
        print("✓ YAMLBuilder imported successfully")
        
        from drugbank_pipeline.framework.msa_handler import MSAHandler
        print("✓ MSAHandler imported successfully")
        
        from drugbank_pipeline.framework.meta_farm_integration import MetaFarmIntegration
        print("✓ MetaFarmIntegration imported successfully")
        
        return True
    except Exception as e:
        print(f"✗ Import failed: {e}")
        return False


def test_config():
    """Test configuration creation and manipulation."""
    print("\nTesting configuration...")
    try:
        from drugbank_pipeline.framework import BoltzConfig
        
        # Test basic creation
        config = BoltzConfig(input_csv="test.csv")
        print("✓ BoltzConfig created with defaults")
        
        # Test to_dict
        config_dict = config.to_dict()
        assert 'input_csv' in config_dict
        print("✓ Configuration serialization works")
        
        # Test method chaining paths
        yaml_path = config.get_full_yaml_output_path()
        key_path = config.get_key_file_path()
        print(f"✓ Configuration paths: {yaml_path}, {key_path}")
        
        return True
    except Exception as e:
        print(f"✗ Configuration test failed: {e}")
        return False


def test_yaml_builder():
    """Test YAML builder functionality."""
    print("\nTesting YAML builder...")
    try:
        from drugbank_pipeline.framework.yaml_builder import YAMLBuilder
        
        # Test protein entry
        protein = YAMLBuilder.build_protein_entry("MKVLWAALLVTFLAGCAKAKAV")
        assert 'id' in protein and 'sequence' in protein
        print("✓ Protein entry built successfully")
        
        # Test ligand entry
        ligand = YAMLBuilder.build_ligand_entry("CC(=O)Oc1ccccc1C(=O)O")
        assert 'id' in ligand and 'smiles' in ligand
        print("✓ Ligand entry built successfully")
        
        # Test complete YAML
        yaml_struct = YAMLBuilder.build_yaml_structure(
            protein_sequence="MKVLWAALLVTFLAGCAKAKAV",
            ligand_smiles="CC(=O)Oc1ccccc1C(=O)O"
        )
        assert 'sequences' in yaml_struct
        assert 'properties' in yaml_struct
        print("✓ Complete YAML structure built successfully")
        
        return True
    except Exception as e:
        print(f"✗ YAML builder test failed: {e}")
        return False


def test_msa_handler():
    """Test MSA handler functionality."""
    print("\nTesting MSA handler...")
    try:
        from drugbank_pipeline.framework.msa_handler import MSAHandler
        
        # Test template validation
        valid_template = "/output/{pilot_head}/msa.csv"
        invalid_template = "/output/msa.csv"
        
        assert MSAHandler.validate_template(valid_template)
        print("✓ Valid template accepted")
        
        assert not MSAHandler.validate_template(invalid_template)
        print("✓ Invalid template rejected")
        
        # Test path formatting
        msa_path = MSAHandler.format_template(valid_template, "pilot_001")
        assert "pilot_001" in msa_path
        print(f"✓ Template formatted: {msa_path}")
        
        # Test get_msa_path
        pilot_msa = MSAHandler.get_msa_path(valid_template, "pilot_001", is_pilot=True)
        assert pilot_msa is None
        print("✓ Pilot returns None for MSA")
        
        regular_msa = MSAHandler.get_msa_path(valid_template, "pilot_001", is_pilot=False)
        assert regular_msa is not None
        print("✓ Regular file gets MSA path")
        
        return True
    except Exception as e:
        print(f"✗ MSA handler test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("="*60)
    print("Boltz-2 Framework Quick Verification")
    print("="*60)
    
    tests = [
        test_imports,
        test_config,
        test_yaml_builder,
        test_msa_handler,
    ]
    
    results = []
    for test in tests:
        results.append(test())
    
    print("\n" + "="*60)
    if all(results):
        print("✓ All tests passed!")
        print("Framework is ready to use.")
        return 0
    else:
        print("✗ Some tests failed!")
        return 1


if __name__ == "__main__":
    sys.exit(main())
