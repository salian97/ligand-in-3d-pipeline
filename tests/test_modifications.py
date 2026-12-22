"""
Modified residues: what we emit, and that Boltz accepts it.

Approved oligonucleotide drugs are almost never plain RNA or DNA. Antisense
drugs and siRNA carry 2'-O-methyl sugars, locked nucleic acid bridges and
phosphorothioate backbones, and those modifications are most of what makes
them drugs -- a phosphorothioate gapmer folded as unmodified RNA is not a
worse model of the drug, it is a model of a different molecule.

Boltz has always been able to express this: `modifications` swaps one residue
of a polymer for a named CCD component. Our builder never emitted the field,
so every nucleic-acid case was modelled unmodified without saying so.

The last class here is the one that matters. It runs Boltz's own parser over
what the builder writes, because every claim in this area is a claim about
another program's behaviour: that it accepts the field on `dna`/`rna`, that
the component lands at the position we asked for, and that a phosphorothioate
-- which modifies the *linkage* between residues, while Boltz substitutes a
*residue* -- can be expressed at all. That last one was genuinely open until
this test was written.

    python -m unittest tests.test_modifications -v
"""

import pickle
import unittest
from pathlib import Path

from ln3d_pipeline.framework.yaml_builder import (
    YAMLBuilder,
    normalise_modifications,
)

#: Boltz's component cache. Absent on any machine that has not run Boltz --
#: a laptop preparing inputs, and CI.
MOLS = Path.home() / ".boltz" / "mols"


def boltz_parser():
    """Boltz's schema parser, or None where Boltz is not installed.

    Imported through a function because `scripts/run_tests_without_boltz.py`
    blocks the import at the finder level to reproduce CI, where Boltz is
    deliberately absent -- it is installed separately under its own licence.
    """
    try:
        from boltz.data.parse.schema import parse_boltz_schema
    except Exception:          # ImportError, or the CI blocker's refusal
        return None
    return parse_boltz_schema


class _Components(dict):
    """Boltz's components, loaded from the cache as they are asked for."""

    def __missing__(self, code):
        path = MOLS / f"{code}.pkl"
        if not path.is_file():
            raise KeyError(code)
        self[code] = pickle.loads(path.read_bytes())
        return self[code]

    def __contains__(self, code):
        return (MOLS / f"{code}.pkl").is_file()


class NormaliseTest(unittest.TestCase):

    def test_both_input_shapes_give_boltzs_shape(self):
        expected = [{"position": 3, "ccd": "OMU"}]
        self.assertEqual(normalise_modifications([(3, "OMU")], 10), expected)
        self.assertEqual(
            normalise_modifications([{"position": 3, "ccd": "omu"}], 10), expected,
            "a lower-case code is the same code")

    def test_they_come_out_sorted(self):
        """So that one input always writes one file -- the golden farm tests
        compare generated YAML byte for byte."""
        out = normalise_modifications([(7, "A2M"), (2, "OMU"), (5, "UPS")], 10)
        self.assertEqual([m["position"] for m in out], [2, 5, 7])

    def test_a_position_past_the_end_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            normalise_modifications([(11, "OMU")], 10)
        self.assertIn("outside a sequence of 10", str(caught.exception))

    def test_position_zero_is_refused_because_boltz_would_take_the_last_residue(self):
        """Boltz does `seq[position - 1]`, so 0 reaches seq[-1] and silently
        modifies the final residue instead of failing."""
        with self.assertRaises(ValueError):
            normalise_modifications([(0, "OMU")], 10)

    def test_two_modifications_on_one_position_are_refused(self):
        """The second assignment overwrites the first, so one of them would
        vanish with no message."""
        with self.assertRaises(ValueError) as caught:
            normalise_modifications([(3, "OMU"), (3, "A2M")], 10)
        self.assertIn("modified twice", str(caught.exception))

    def test_the_same_modification_twice_is_harmless(self):
        self.assertEqual(normalise_modifications([(3, "OMU"), (3, "OMU")], 10),
                         [{"position": 3, "ccd": "OMU"}])

    def test_nonsense_is_refused_rather_than_passed_to_boltz(self):
        for bad in ([(3, "")], [(3, "not a code")], [(3, "TOOLONG")], [("x", "OMU")],
                    [{"ccd": "OMU"}], ["OMU"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalise_modifications(bad, 10)

    def test_five_character_codes_are_allowed(self):
        """Three characters was the PDB's rule until they ran out; the cache
        carries codes like A1AAZ."""
        self.assertEqual(normalise_modifications([(1, "A1AAZ")], 10)[0]["ccd"], "A1AAZ")


class BuildEntityTest(unittest.TestCase):

    def test_a_nucleic_acid_entity_carries_them(self):
        entity = YAMLBuilder.build_entity(
            "rna", "B", sequence="GCUUCGGCAG", modifications=[(3, "OMU")])
        self.assertEqual(entity["rna"]["modifications"], [{"position": 3, "ccd": "OMU"}])

    def test_every_polymer_may_have_them(self):
        """Boltz reads the field for protein, dna and rna alike -- a
        phosphoserine is the same mechanism as a 2'-O-methyl."""
        for key, sequence in (("protein", "MKVLWAAL"), ("dna", "GGTTGGTG"),
                              ("rna", "GCUUCGGC")):
            with self.subTest(entity=key):
                entity = YAMLBuilder.build_entity(
                    key, "A", sequence=sequence, modifications=[(2, "OMU")])
                self.assertIn("modifications", entity[key])

    def test_a_ligand_may_not(self):
        """Boltz reads the field for polymers only, so a ligand carrying it
        would be modelled unmodified with no complaint."""
        with self.assertRaises(ValueError) as caught:
            YAMLBuilder.build_entity("ligand", "B", smiles="CCO",
                                     modifications=[(1, "OMU")])
        self.assertIn("polymers only", str(caught.exception))

    def test_asking_for_none_changes_nothing(self):
        """Every case that existed before this feature must write the same
        file it wrote before."""
        plain = YAMLBuilder.build_entity("rna", "B", sequence="GCUUCGGCAG")
        self.assertEqual(plain, {"rna": {"id": "B", "sequence": "GCUUCGGCAG"}})
        self.assertEqual(
            YAMLBuilder.build_entity("rna", "B", sequence="GCUUCGGCAG",
                                     modifications=[]),
            plain)

    def test_the_position_is_checked_against_this_sequence(self):
        with self.assertRaises(ValueError):
            YAMLBuilder.build_entity("rna", "B", sequence="GCUU",
                                     modifications=[(9, "OMU")])


class ParseCellTest(unittest.TestCase):
    """The compact form a curator writes in a spreadsheet cell."""

    def test_one_position(self):
        from ln3d_pipeline.schema import parse_modifications
        self.assertEqual(parse_modifications("3:OMU"), [(3, "OMU")])

    def test_a_range_covers_every_position_in_it(self):
        """A phosphorothioate gapmer is modified across most of its backbone;
        writing it out position by position is how a curator makes mistakes."""
        from ln3d_pipeline.schema import parse_modifications
        self.assertEqual(parse_modifications("1-4:UPS"),
                         [(1, "UPS"), (2, "UPS"), (3, "UPS"), (4, "UPS")])

    def test_separators_a_spreadsheet_produces(self):
        from ln3d_pipeline.schema import parse_modifications
        expected = [(1, "OMC"), (5, "A2M")]
        for text in ("1:OMC,5:A2M", "1:OMC, 5:A2M", "1:OMC; 5:A2M", "1:OMC 5:A2M"):
            with self.subTest(text=text):
                self.assertEqual(parse_modifications(text), expected)

    def test_an_empty_cell_is_no_modifications(self):
        from ln3d_pipeline.schema import parse_modifications
        for empty in ("", None, "   ", float("nan")):
            with self.subTest(empty=empty):
                self.assertEqual(parse_modifications(empty), [])

    def test_an_empty_cell_cannot_be_read_as_the_text_nan(self):
        """A float NaN is truthy, so `str(value or "")` keeps it and the
        parser then refuses the literal string "nan" as malformed. The same
        trap sits under parse_residue_selection, which is why both go through
        one helper."""
        from ln3d_pipeline.schema import parse_residue_selection
        self.assertEqual(parse_residue_selection(float("nan")), [])

    def test_nonsense_is_refused(self):
        from ln3d_pipeline.schema import parse_modifications
        for bad in ("OMU", "3-OMU", "3:", ":OMU", "x:OMU", "5-1:UPS", "3:TOOLONG"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_modifications(bad)

    def test_chains_split_on_the_sequence_separator(self):
        """A double-stranded siRNA is two chains, and its two strands are
        modified differently."""
        from ln3d_pipeline.schema import modifications_by_chain
        self.assertEqual(modifications_by_chain("1:UPS | 2:OMC"),
                         [[(1, "UPS")], [(2, "OMC")]])

    def test_one_group_is_the_first_chain(self):
        from ln3d_pipeline.schema import modifications_by_chain
        self.assertEqual(modifications_by_chain("3:OMU"), [[(3, "OMU")]])

    def test_the_chain_separator_is_not_a_separator_inside_a_chain(self):
        """Otherwise a two-chain cell would collapse into one chain's worth
        of modifications, silently applied to the wrong strand."""
        from ln3d_pipeline.schema import parse_modifications
        with self.assertRaises(ValueError):
            parse_modifications("1:UPS | 2:OMC")


class ThroughStageATest(unittest.TestCase):
    """A row with modifications, into the YAML a farm would run."""

    def generate(self, **cells):
        from ln3d_pipeline.framework.config import BoltzConfig
        from ln3d_pipeline.framework.yaml_generator import BoltzYAMLGenerator

        row = {"Ligand ID": "DB1", "Target ID": "P1",
               "Target Sequence": "MKVLWAALLVTFLAG", "Ligand Type": "rna",
               "Ligand Sequence": "GCUUCGGCAG", **cells}
        generator = BoltzYAMLGenerator(BoltzConfig(input_csv="unused.csv"))
        return generator._build_case(row, lambda sequence: None)

    def entity(self, case, key):
        return next(e[key] for e in case["sequences"] if key in e)

    def test_a_modified_oligo_reaches_the_yaml(self):
        case = self.generate(**{"Ligand Modifications": "1-3:UPS, 7:OMU"})
        self.assertEqual(
            self.entity(case, "rna")["modifications"],
            [{"position": 1, "ccd": "UPS"}, {"position": 2, "ccd": "UPS"},
             {"position": 3, "ccd": "UPS"}, {"position": 7, "ccd": "OMU"}])

    def test_a_row_without_the_column_is_unchanged(self):
        """Every input written before this column existed must generate the
        file it generated before."""
        self.assertNotIn("modifications", self.entity(self.generate(), "rna"))

    def test_the_target_can_be_modified_too(self):
        case = self.generate(**{"Target Modifications": "2:SEP"})
        self.assertEqual(self.entity(case, "protein")["modifications"],
                         [{"position": 2, "ccd": "SEP"}])

    def test_a_position_past_the_sequence_is_refused(self):
        with self.assertRaises(ValueError):
            self.generate(**{"Ligand Modifications": "99:OMU"})

    def test_more_chain_groups_than_chains_is_refused(self):
        """The curator and the sequence column disagree about how many
        chains this molecule has; guessing would modify the wrong strand."""
        with self.assertRaises(ValueError) as caught:
            self.generate(**{"Ligand Modifications": "1:UPS | 2:OMC"})
        self.assertIn("describes 2 chains", str(caught.exception))

    def test_a_small_molecule_cannot_carry_them(self):
        with self.assertRaises(ValueError) as caught:
            self.generate(**{"Ligand Type": "small_molecule", "Ligand SMILES": "CCO",
                             "Ligand Sequence": "", "Ligand Modifications": "1:OMU"})
        self.assertIn("polymers only", str(caught.exception))

    def test_the_heading_folds_like_every_other(self):
        from ln3d_pipeline.schema import canonical_heading, LIGAND_MODIFICATIONS_COLUMN
        for heading in ("Ligand Modifications", "ligand_modifications",
                        "LIGAND-MODIFICATIONS", "Drug Modifications"):
            with self.subTest(heading=heading):
                self.assertEqual(canonical_heading(heading), LIGAND_MODIFICATIONS_COLUMN)


class BadCellDropsItsOwnRowTest(unittest.TestCase):
    """An unreadable cell is one curator's typo in one row.

    The YAML generator has no per-row recovery -- it raises, and Stage A
    stops for the whole file. So the *shape* of these cells is checked during
    filtering instead, where a bad row is dropped with a reason and every
    other row still runs. This is the same arrangement as an unparseable
    SMILES, and for the same reason.
    """

    def run_stage_a(self, rows):
        import csv as csv_module
        from tempfile import TemporaryDirectory
        from unittest import mock
        from ln3d_pipeline.config import cluster_settings as cs
        from ln3d_pipeline.generate_yamls import run as stage_a

        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        work = Path(tmp.name)
        source = work / "input.csv"
        headings = ["Ligand ID", "Ligand Type", "Ligand Sequence", "Ligand Modifications",
                    "Target ID", "Target Sequence"]
        with open(source, "w", newline="") as handle:
            writer = csv_module.writer(handle)
            writer.writerow(headings)
            writer.writerows(rows)

        state = work / "state"
        with mock.patch.object(cs, "STATE_DIR", state), \
                mock.patch.object(cs, "RUN_LEDGER_PATH", state / "ledger.csv"), \
                mock.patch.object(cs, "GENERATE_CONFORMERS", False), \
                mock.patch("builtins.print"):
            stats = stage_a(work / "run", source)
        return stats, work / "run"

    def test_the_bad_row_is_dropped_and_the_good_one_still_runs(self):
        import csv as csv_module

        good = ["DB1", "rna", "GCUUCGGCAG", "3:OMU", "P1", "MKVLWAALLVTFLAG"]
        bad = ["DB2", "rna", "GCUUCGGCAG", "three:OMU", "P2", "MKVLWAALLVTFLAGQ"]
        stats, run_dir = self.run_stage_a([good, bad])

        self.assertEqual(stats["total_files"], 1, "the good row still generated")
        self.assertEqual(stats["n_filtered_out"], 1)
        with open(run_dir / "filtered_out.csv") as handle:
            dropped = list(csv_module.DictReader(handle))
        self.assertEqual([d["Ligand ID"] for d in dropped], ["DB2"])
        self.assertIn("position:CCD", dropped[0]["reason"])

    def test_a_file_of_only_good_rows_is_untouched(self):
        good = ["DB1", "rna", "GCUUCGGCAG", "1-3:UPS", "P1", "MKVLWAALLVTFLAG"]
        stats, _ = self.run_stage_a([good])
        self.assertEqual((stats["total_files"], stats["n_filtered_out"]), (1, 0))


@unittest.skipUnless(boltz_parser() and MOLS.is_dir(),
                     "needs Boltz and its component cache")
class BoltzAcceptsThemTest(unittest.TestCase):
    """Run Boltz's own parser over what the builder writes.

    Every assertion here is about another program's behaviour, so reading its
    source is not enough: these call it.
    """

    SEQUENCE = "GCUUCGGCAG"

    def parse(self, **kwargs):
        entity = YAMLBuilder.build_entity("rna", "B", sequence=self.SEQUENCE, **kwargs)
        schema = {"version": 1, "sequences": [entity]}
        target = boltz_parser()("case", schema, _Components(), MOLS, boltz_2=True)
        return target.structure

    def residue_names(self, structure):
        return [r["name"] for r in structure.residues]

    def test_an_unmodified_chain_is_the_plain_sequence(self):
        self.assertEqual(self.residue_names(self.parse()), list(self.SEQUENCE))

    def test_a_modification_lands_exactly_where_it_was_asked_for(self):
        names = self.residue_names(self.parse(modifications=[(3, "OMU")]))
        self.assertEqual(names[2], "OMU")
        self.assertEqual(names[:2] + names[3:], list(self.SEQUENCE)[:2] + list(self.SEQUENCE)[3:],
                         "no other residue moved or changed")

    def test_several_modifications_apply_together(self):
        names = self.residue_names(self.parse(modifications=[(1, "OMC"), (5, "A2M")]))
        self.assertEqual((names[0], names[4]), ("OMC", "A2M"))

    def test_a_phosphorothioate_linkage_can_be_expressed(self):
        """The question this whole feature turned on. A phosphorothioate
        replaces a non-bridging oxygen in the linkage *between* residues,
        while Boltz substitutes a *residue* -- so it was not obvious that one
        could express the other. It can: the thiophosphate belongs to the
        residue 5' of the linkage, and Boltz parses it into the chain with
        its bridging oxygens intact, ready to link on both sides.

        What this does NOT show is that the prediction is any good. Few
        phosphorothioate structures exist in the PDB, so the model may simply
        decorate an unmodified geometry with a sulfur. Representable is not
        accurate, and the manuscript should not claim otherwise.
        """
        structure = self.parse(modifications=[(5, "UPS")])
        self.assertEqual(self.residue_names(structure)[4], "UPS")

        residue = structure.residues[4]
        atoms = [structure.atoms[i]["name"]
                 for i in range(residue["atom_idx"], residue["atom_idx"] + residue["atom_num"])]
        self.assertIn("S1P", atoms, "the non-bridging sulfur that makes it a thiophosphate")
        self.assertIn("P", atoms)
        for bridging in ("O5'", "O3'"):
            self.assertIn(bridging, atoms, "still able to link to its neighbours")

    def test_a_code_the_cache_does_not_hold_fails_loudly(self):
        """`OMG` is 2'-O-methylguanosine in the PDB's dictionary and is NOT
        in this cache, while OMU and OMC are -- so a plausible code can still
        be absent. It must raise rather than silently fold an unmodified
        residue.
        """
        with self.assertRaises(Exception):
            self.parse(modifications=[(3, "OMG")])


if __name__ == "__main__":
    unittest.main()
