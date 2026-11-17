"""
Boltz-2 Framework: A modular, reusable library for generating Boltz-2 input YAML files
with support for mass parallelization via meta-farm.
"""

__version__ = "1.0.0"

__all__ = [
    'BoltzYAMLGenerator',
    'BoltzConfig',
    'DataProcessor',
]


def __getattr__(name):
    # Lazy imports: yaml_generator.py pulls in pandas, which standalone
    # scripts in this package (precompute_msas, patch_msa_references,
    # farm_status, meta_farm_integration) don't need. Importing them with
    # `python -m drugbank_pipeline.framework.<script>` would otherwise fail in any
    # environment (e.g. a boltz venv) that doesn't have pandas installed.
    if name == 'BoltzYAMLGenerator':
        from .yaml_generator import BoltzYAMLGenerator
        return BoltzYAMLGenerator
    if name == 'BoltzConfig':
        from .config import BoltzConfig
        return BoltzConfig
    if name == 'DataProcessor':
        from .data_processor import DataProcessor
        return DataProcessor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
