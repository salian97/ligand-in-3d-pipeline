"""
Golden-YAML tests for ln3d_pipeline.framework.yaml_builder.

Each of the five ligand types the schema supports is built and compared
against the exact YAML text it must produce. These are deliberately
brittle: the file is a contract with Boltz-2's input parser, and a silent
change in shape is the kind of thing that only shows up hours later as a
farm of failed cases. If one of these breaks, the question to ask is
whether Boltz still accepts the new shape, not whether to update the
expected string.

Every behaviour asserted here was verified against boltz 2.2.1's own
source rather than inferred:

* affinity requires a `ligand` chain -- anything else raises "Chain X is
  not a ligand! Affinity is currently only supported for ligands."
* exactly one affinity binder is permitted
* `msa` belongs on protein entities only
* a ligand entity carries `smiles` or `ccd`, never both
"""

import unittest

import yaml

from ln3d_pipeline.framework.yaml_builder import (
    ENTITY_KEY_BY_LIGAND_TYPE,
    MSA_ENTITY_KEYS,
    POLYMER_ENTITY_KEYS,
    YAMLBuilder,
    entity_key_for_ligand_type,
)

TARGET = "MKVLWAALLVTFLAGCAKA"
PARTNER = "GIVEQCCTSICSLYQLENYCN"
DNA = "ATGCATGCATGC"
RNA = "AUGCAUGCAUGC"


def dump(case) -> str:
    """Serialise exactly as yaml_generator writes a case to disk."""
    return yaml.dump(case, default_flow_style=False, sort_keys=False)


class GoldenCaseTest(unittest.TestCase):
    """One golden file per ligand type, as section 2.2 enumerates them."""

    def protein_target(self, chain_id="A", msa="/msa/target.csv"):
        return YAMLBuilder.build_entity(
            "protein", chain_id, sequence=TARGET, msa_path=msa
        )

    def test_small_molecule_given_as_smiles(self):
        ligand = YAMLBuilder.build_entity("ligand", "B", smiles="CCO")
        self.assertEqual(
            dump(YAMLBuilder.build_complex([self.protein_target()], [ligand])),
            "sequences:\n"
            "- protein:\n"
            "    id: A\n"
            f"    sequence: {TARGET}\n"
            "    msa: /msa/target.csv\n"
            "- ligand:\n"
            "    id: B\n"
            "    smiles: CCO\n"
            "properties:\n"
            "- affinity:\n"
            "    binder: B\n",
        )

    def test_small_molecule_given_as_a_ccd_code(self):
        ligand = YAMLBuilder.build_entity("ligand", "B", ccd="HEM")
        self.assertEqual(
            dump(YAMLBuilder.build_complex([self.protein_target()], [ligand])),
            "sequences:\n"
            "- protein:\n"
            "    id: A\n"
            f"    sequence: {TARGET}\n"
            "    msa: /msa/target.csv\n"
            "- ligand:\n"
            "    id: B\n"
            "    ccd: HEM\n"
            "properties:\n"
            "- affinity:\n"
            "    binder: B\n",
        )

    def test_protein_protein_carries_no_affinity_block(self):
        partner = YAMLBuilder.build_entity(
            "protein", "B", sequence=PARTNER, msa_path="/msa/partner.csv"
        )
        text = dump(YAMLBuilder.build_complex([self.protein_target()], [partner]))
        self.assertEqual(
            text,
            "sequences:\n"
            "- protein:\n"
            "    id: A\n"
            f"    sequence: {TARGET}\n"
            "    msa: /msa/target.csv\n"
            "- protein:\n"
            "    id: B\n"
            f"    sequence: {PARTNER}\n"
            "    msa: /msa/partner.csv\n",
        )
        self.assertNotIn("properties", text)
        self.assertNotIn("affinity", text)

    def test_an_antibody_is_modelled_as_a_protein_chain(self):
        self.assertEqual(ENTITY_KEY_BY_LIGAND_TYPE["antibody"], "protein")
        antibody = YAMLBuilder.build_entity(
            "protein", "B", sequence=PARTNER, msa_path="/msa/ab.csv"
        )
        text = dump(YAMLBuilder.build_complex([self.protein_target()], [antibody]))
        self.assertIn("- protein:\n    id: B\n", text)
        self.assertNotIn("affinity", text)

    def test_protein_dna_carries_no_affinity_and_no_msa_on_the_dna(self):
        dna = YAMLBuilder.build_entity("dna", "B", sequence=DNA, msa_path="/msa/x.csv")
        self.assertEqual(
            dump(YAMLBuilder.build_complex([self.protein_target()], [dna])),
            "sequences:\n"
            "- protein:\n"
            "    id: A\n"
            f"    sequence: {TARGET}\n"
            "    msa: /msa/target.csv\n"
            "- dna:\n"
            "    id: B\n"
            f"    sequence: {DNA}\n",
        )

    def test_protein_rna_carries_no_affinity_and_no_msa_on_the_rna(self):
        rna = YAMLBuilder.build_entity("rna", "B", sequence=RNA, msa_path="/msa/x.csv")
        self.assertEqual(
            dump(YAMLBuilder.build_complex([self.protein_target()], [rna])),
            "sequences:\n"
            "- protein:\n"
            "    id: A\n"
            f"    sequence: {TARGET}\n"
            "    msa: /msa/target.csv\n"
            "- rna:\n"
            "    id: B\n"
            f"    sequence: {RNA}\n",
        )

    def test_a_multi_chain_target_keeps_one_affinity_binder(self):
        """A dimeric target plus one small molecule is still an affinity case."""
        case = YAMLBuilder.build_complex(
            [self.protein_target("A"),
             YAMLBuilder.build_entity("protein", "B", sequence=PARTNER, msa_path="/msa/p.csv")],
            [YAMLBuilder.build_entity("ligand", "C", smiles="CCO")],
        )
        self.assertEqual(case["properties"], [{"affinity": {"binder": "C"}}])
        self.assertEqual(len(case["sequences"]), 3)


class AffinityRuleTest(unittest.TestCase):
    """Boltz accepts exactly one affinity binder, and it must be a ligand."""

    def test_only_a_ligand_entity_supports_affinity(self):
        ligand = YAMLBuilder.build_entity("ligand", "B", smiles="CCO")
        protein = YAMLBuilder.build_entity("protein", "B", sequence=PARTNER)
        self.assertTrue(YAMLBuilder.supports_affinity(ligand))
        self.assertFalse(YAMLBuilder.supports_affinity(protein))

    def test_two_ligand_chains_get_no_binder(self):
        heavy = YAMLBuilder.build_entity("protein", "B", sequence=PARTNER)
        light = YAMLBuilder.build_entity("protein", "C", sequence=PARTNER)
        self.assertIsNone(YAMLBuilder.affinity_binder([heavy, light]))

    def test_two_small_molecules_get_no_binder(self):
        first = YAMLBuilder.build_entity("ligand", "B", smiles="CCO")
        second = YAMLBuilder.build_entity("ligand", "C", smiles="CCC")
        self.assertIsNone(
            YAMLBuilder.affinity_binder([first, second]),
            "Boltz permits exactly one affinity binder",
        )

    def test_affinity_can_be_suppressed_explicitly(self):
        target = YAMLBuilder.build_entity("protein", "A", sequence=TARGET)
        ligand = YAMLBuilder.build_entity("ligand", "B", smiles="CCO")
        case = YAMLBuilder.build_complex([target], [ligand], include_affinity=False)
        self.assertNotIn("properties", case)

    def test_a_ligand_free_case_is_valid_and_carries_no_affinity(self):
        """Folding an *unbound* partner is how HADDOCK3 gets its coordinates.

        An antibody Fv on its own, or a lone antigen chain, is a legitimate
        Boltz-2 case. It must carry no affinity block, because there is no
        binder -- Boltz rejects an affinity block whose binder is not a
        `ligand` chain.
        """
        target = YAMLBuilder.build_entity("protein", "A", sequence=TARGET)
        case = YAMLBuilder.build_complex([target], [], include_affinity=True)
        self.assertEqual(len(case["sequences"]), 1)
        self.assertNotIn("properties", case)

    def test_a_case_with_no_entities_at_all_is_still_refused(self):
        """Permitting an empty ligand list must not permit an empty case."""
        with self.assertRaises(ValueError):
            YAMLBuilder.build_complex([], [])


class EntityValidationTest(unittest.TestCase):
    """build_entity refuses shapes Boltz would reject, at build time."""

    def test_a_polymer_needs_a_sequence(self):
        for key in POLYMER_ENTITY_KEYS:
            with self.subTest(entity=key):
                with self.assertRaises(ValueError):
                    YAMLBuilder.build_entity(key, "A", sequence="")

    def test_a_ligand_needs_exactly_one_representation(self):
        with self.assertRaises(ValueError):
            YAMLBuilder.build_entity("ligand", "B")
        with self.assertRaises(ValueError):
            YAMLBuilder.build_entity("ligand", "B", smiles="CCO", ccd="HEM")

    def test_an_unknown_entity_type_is_rejected(self):
        with self.assertRaises(ValueError):
            YAMLBuilder.build_entity("peptide", "A", sequence=TARGET)

    def test_msa_is_only_written_on_protein_entities(self):
        self.assertEqual(MSA_ENTITY_KEYS, ("protein",))
        for key, sequence in (("dna", DNA), ("rna", RNA)):
            with self.subTest(entity=key):
                entity = YAMLBuilder.build_entity(
                    key, "B", sequence=sequence, msa_path="/msa/x.csv"
                )
                self.assertNotIn("msa", entity[key])


class LigandTypeRoutingTest(unittest.TestCase):
    """Every schema ligand type maps to a Boltz entity key."""

    def test_all_five_types_route(self):
        self.assertEqual(
            {t: entity_key_for_ligand_type(t) for t in ENTITY_KEY_BY_LIGAND_TYPE},
            {"small_molecule": "ligand", "protein": "protein",
             "antibody": "protein", "dna": "dna", "rna": "rna"},
        )

    def test_routing_tolerates_spelling(self):
        for spelling in ("small_molecule", "Small Molecule", "SMALL-MOLECULE"):
            with self.subTest(spelling=spelling):
                self.assertEqual(entity_key_for_ligand_type(spelling), "ligand")

    def test_an_unknown_type_routes_nowhere(self):
        self.assertIsNone(entity_key_for_ligand_type("peptoid"))


class ChainAllocationTest(unittest.TestCase):
    def test_chain_ids_come_from_the_alphabet_in_order(self):
        self.assertEqual(YAMLBuilder.chain_ids(3), ["A", "B", "C"])

    def test_allocation_can_continue_from_an_offset(self):
        self.assertEqual(YAMLBuilder.chain_ids(2, start=1), ["B", "C"])


class LegacyWrapperTest(unittest.TestCase):
    """The two-argument signature other users of this framework still call."""

    def test_it_matches_the_equivalent_build_complex_call(self):
        legacy = YAMLBuilder.build_yaml_structure(TARGET, "CCO", msa_path="/msa/t.csv")
        explicit = YAMLBuilder.build_complex(
            [YAMLBuilder.build_entity("protein", "A", sequence=TARGET, msa_path="/msa/t.csv")],
            [YAMLBuilder.build_entity("ligand", "B", smiles="CCO")],
        )
        self.assertEqual(dump(legacy), dump(explicit))


if __name__ == "__main__":
    unittest.main()
