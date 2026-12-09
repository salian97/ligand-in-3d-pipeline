"""
MSA (Multiple Sequence Alignment) path handling.
Manages MSA paths for pilot and subsequent files in Boltz-2 calculations.

Precomputed MSAs are cached per *sequence*, not per target identifier. An MSA
is a function of the sequence alone, and Boltz enforces as much -- "All
proteins with the same sequence must share the same MSA!" -- so two
identifiers carrying the same sequence must resolve to one file. Keying by
sequence also means a protein that appears as a target in one row and as the
ligand in another is searched for once, and gives a cache key to chains that
have no identifier column of their own.
"""

import hashlib
import os
from typing import Optional


def msa_key(sequence: str) -> str:
    """Stable cache key for one protein sequence."""
    normalised = "".join(str(sequence).split()).upper()
    return hashlib.sha256(normalised.encode()).hexdigest()[:16]


#: Alignment formats Boltz accepts, in the order they are looked for.
#: `.csv` first because it is what the ColabFold server returns and what
#: every existing cache holds; `.a3m` is what a local MMseqs2 search writes.
#: Boltz reads both (`boltz/main.py`), so neither needs converting -- but
#: they are not equivalent: only the csv form carries the taxonomy ids that
#: multimer pairing needs. See ln3d_pipeline.msa.base.
MSA_SUFFIXES = (".csv", ".a3m")


def precomputed_msa_path(msa_dir: str, sequence: str) -> str:
    """Where this sequence's precomputed MSA lives, whether or not it exists.

    Returns an existing file when there is one, in MSA_SUFFIXES order, and
    otherwise the `.csv` path -- so a caller testing `os.path.isfile` on the
    result behaves exactly as it did before a second format existed.
    """
    key = msa_key(sequence)
    for suffix in MSA_SUFFIXES:
        candidate = os.path.join(str(msa_dir), f"{key}{suffix}")
        if os.path.isfile(candidate):
            return candidate
    return os.path.join(str(msa_dir), f"{key}{MSA_SUFFIXES[0]}")


class MSAHandler:
    """
    Handles MSA path generation and management for Boltz-2 calculations.
    Supports pilot files (generating MSA) and regular files (using pilot MSA).
    """
    
    @staticmethod
    def get_msa_path(
        msa_template: Optional[str],
        pilot_head: str,
        is_pilot: bool = False
    ) -> Optional[str]:
        """
        Get MSA path for a file.
        
        Args:
            msa_template: Template string with {pilot_head} placeholder
            pilot_head: Base filename of pilot (without extension)
            is_pilot: Whether this is a pilot file
            
        Returns:
            MSA path if applicable, None otherwise
        """
        if is_pilot or not msa_template:
            return None
        
        # Replace placeholder with actual pilot head
        msa_path = msa_template.format(pilot_head=pilot_head)
        return msa_path
    
    @staticmethod
    def validate_template(template: str) -> bool:
        """
        Validate that template has required placeholder.
        
        Args:
            template: MSA template string
            
        Returns:
            True if template contains {pilot_head} placeholder
        """
        return "{pilot_head}" in template
    
    @staticmethod
    def format_template(template: str, pilot_head: str) -> str:
        """
        Format MSA template with actual pilot head.
        
        Args:
            template: MSA template string with {pilot_head} placeholder
            pilot_head: Base filename of pilot
            
        Returns:
            Formatted MSA path
        """
        if not MSAHandler.validate_template(template):
            raise ValueError(f"Template must contain '{{pilot_head}}' placeholder: {template}")
        
        return template.format(pilot_head=pilot_head)
