"""A nucleic acid with more than one chain is still a nucleic acid.

Type inference decides DNA or RNA by checking that a sequence uses only
nucleotide letters. A multi-chain sequence carries `|` between its chains --
double-stranded DNA is the ordinary case, not an exotic one -- and `|` is not
a nucleotide letter, so the test failed and the row fell through to protein.

It is then modelled as a different molecule entirely. Nothing reports a
problem, because inference has no notion of being unsure; it simply returns
the fallback.

The length rule is kept and applied to the chains together. It exists so a
short protein of alanine, cysteine, glycine and threonine is not mistaken for
DNA, and that argument is about how much evidence there is in total, not how
it is divided between chains.
"""

import unittest

from ln3d_pipeline.schema import (
    CHAIN_SEPARATOR, LigandType, infer_ligand_type,
)

DNA = "ATGCATGCATGCATGC"
RNA = "AUGCAUGCAUGCAUGC"
PROTEIN = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"


def row(sequence):
    """A ligand row carrying only a sequence, so inference has to decide."""
    return {"Ligand ID": "L1", "Ligand Sequence": sequence}


class SingleChainTest(unittest.TestCase):
    """The behaviour that already worked, pinned so the fix cannot cost it."""

    def test_dna(self):
        self.assertIs(infer_ligand_type(row(DNA)), LigandType.DNA)

    def test_rna(self):
        self.assertIs(infer_ligand_type(row(RNA)), LigandType.RNA)

    def test_protein_is_not_a_nucleic_acid(self):
        self.assertIsNot(infer_ligand_type(row(PROTEIN)), LigandType.DNA)
        self.assertIsNot(infer_ligand_type(row(PROTEIN)), LigandType.RNA)

    def test_a_short_sequence_is_not_guessed(self):
        """ACGT is a plausible four-residue protein, so the rule stays."""
        self.assertIsNot(infer_ligand_type(row("ACGT")), LigandType.DNA)


class MultiChainTest(unittest.TestCase):

    def test_double_stranded_dna(self):
        sequence = f"{DNA}{CHAIN_SEPARATOR}{DNA}"
        self.assertIs(infer_ligand_type(row(sequence)), LigandType.DNA,
                      "two DNA chains were not recognised as DNA")

    def test_two_rna_chains(self):
        sequence = f"{RNA}{CHAIN_SEPARATOR}{RNA}"
        self.assertIs(infer_ligand_type(row(sequence)), LigandType.RNA)

    def test_three_chains(self):
        sequence = CHAIN_SEPARATOR.join([DNA, DNA, DNA])
        self.assertIs(infer_ligand_type(row(sequence)), LigandType.DNA)

    def test_surrounding_space_does_not_defeat_it(self):
        sequence = f" {DNA} {CHAIN_SEPARATOR} {DNA} "
        self.assertIs(infer_ligand_type(row(sequence)), LigandType.DNA)

    def test_short_chains_that_are_long_together(self):
        """Eight bases twice is sixteen bases of evidence."""
        sequence = f"ATGCATGC{CHAIN_SEPARATOR}ATGCATGC"
        self.assertIs(infer_ligand_type(row(sequence)), LigandType.DNA)

    def test_a_multi_chain_protein_is_still_not_a_nucleic_acid(self):
        sequence = f"{PROTEIN}{CHAIN_SEPARATOR}{PROTEIN}"
        self.assertIsNot(infer_ligand_type(row(sequence)), LigandType.DNA)
        self.assertIsNot(infer_ligand_type(row(sequence)), LigandType.RNA)

    def test_a_protein_chain_alongside_a_dna_chain_is_not_dna(self):
        """One chain of nucleotides does not make the whole thing DNA."""
        sequence = f"{DNA}{CHAIN_SEPARATOR}{PROTEIN}"
        self.assertIsNot(infer_ligand_type(row(sequence)), LigandType.DNA)

    def test_dna_and_rna_together_is_not_guessed(self):
        """T and U in one molecule is not something to infer from; a hybrid
        should be declared, not assumed."""
        sequence = f"{DNA}{CHAIN_SEPARATOR}{RNA}"
        self.assertIsNot(infer_ligand_type(row(sequence)), LigandType.DNA)
        self.assertIsNot(infer_ligand_type(row(sequence)), LigandType.RNA)

    def test_an_empty_chain_is_ignored(self):
        sequence = f"{DNA}{CHAIN_SEPARATOR}"
        self.assertIs(infer_ligand_type(row(sequence)), LigandType.DNA)

    def test_separators_alone_are_not_a_nucleic_acid(self):
        sequence = CHAIN_SEPARATOR * 20
        self.assertIsNot(infer_ligand_type(row(sequence)), LigandType.DNA)


if __name__ == "__main__":
    unittest.main()
