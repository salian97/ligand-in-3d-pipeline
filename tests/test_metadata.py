"""
Tests for the PubChem metadata cross-check (paper section 2.2).

The fixture is a trimmed copy of a real PubChem response for aspirin,
recorded 2026-12-08. Two details of it were only discovered by looking:
`MolecularWeight` arrives as a **string**, and the SMILES field is called
`SMILES`, not `CanonicalSMILES` as older documentation says.

Run from the repository root, inside this project's venv:

    python -m unittest tests.test_metadata -v
"""

import unittest

from ln3d_pipeline.connectors.metadata import (
    AGREES,
    DIFFERS,
    NOT_CLAIMED,
    SKIPPED,
    UNAVAILABLE,
    PubChemSource,
    check_frame,
)
from ln3d_pipeline.connectors.structures import HttpClient, StructureUnavailable

ASPIRIN_KEY = "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
ASPIRIN = {"PropertyTable": {"Properties": [{
    "CID": 2244,
    "MolecularFormula": "C9H8O4",
    "MolecularWeight": "180.16",            # a string, not a number
    "SMILES": "CC(=O)OC1=CC=CC=C1C(=O)O",
    "InChI": "InChI=1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11)12/h2-5H,1H3,(H,11,12)",
    "InChIKey": ASPIRIN_KEY,
}]}}


class FakeHttp(HttpClient):
    def __init__(self, payload=None, error=None):
        super().__init__(sleep=lambda _: None)
        self.payload = payload
        self.error = error
        self.requested = []

    def get_json(self, url):
        self.requested.append(url)
        if self.error:
            raise self.error
        if self.payload is None:
            raise StructureUnavailable("404")
        return self.payload


def source():
    return PubChemSource(FakeHttp(ASPIRIN))


def verdicts(checks):
    return {c.field: c.verdict for c in checks}


def row(**overrides):
    base = {
        "Ligand InChIKey": ASPIRIN_KEY,
        "Ligand Molecular Formula": "C9H8O4",
        "Ligand Molecular Weight": "180.16",
        "Ligand SMILES": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "Ligand InChI": ASPIRIN["PropertyTable"]["Properties"][0]["InChI"],
    }
    base.update(overrides)
    return base


class AgreementTest(unittest.TestCase):
    def test_a_correct_record_agrees_on_every_field(self):
        self.assertEqual(
            set(verdicts(source().check_row(row())).values()), {AGREES}
        )


class FormulaTest(unittest.TestCase):
    def test_a_wrong_formula_is_caught(self):
        checks = verdicts(source().check_row(row(**{"Ligand Molecular Formula": "C9H9O4"})))
        self.assertEqual(checks["Ligand Molecular Formula"], DIFFERS)

    def test_whitespace_is_not_a_difference(self):
        checks = verdicts(source().check_row(row(**{"Ligand Molecular Formula": "C9 H8 O4"})))
        self.assertEqual(checks["Ligand Molecular Formula"], AGREES)


class MolecularWeightTest(unittest.TestCase):
    def test_rounding_between_sources_is_tolerated(self):
        """180.2 against 180.16 is two databases rounding, not a discrepancy."""
        checks = verdicts(source().check_row(row(**{"Ligand Molecular Weight": "180.2"})))
        self.assertEqual(checks["Ligand Molecular Weight"], AGREES)

    def test_a_salt_form_is_reported_not_absorbed(self):
        """Aspirin's sodium salt is ~22 Da heavier. That is a real difference
        about which compound the row describes, and the tolerance must be
        tight enough to surface it."""
        found = [c for c in source().check_row(row(**{"Ligand Molecular Weight": "202.14"}))
                 if c.field == "Ligand Molecular Weight"][0]
        self.assertEqual(found.verdict, DIFFERS)
        self.assertIn("salt", found.note)

    def test_a_non_numeric_weight_is_skipped_not_called_a_difference(self):
        checks = verdicts(source().check_row(row(**{"Ligand Molecular Weight": "about 180"})))
        self.assertEqual(checks["Ligand Molecular Weight"], SKIPPED)


class SmilesTest(unittest.TestCase):
    def test_the_same_molecule_written_differently_agrees(self):
        """The check that decides whether this feature is usable at all.
        Two toolkits write the same molecule differently, so a literal
        comparison would report disagreement on nearly every row and teach
        people to ignore the output."""
        checks = verdicts(source().check_row(
            row(**{"Ligand SMILES": "OC(=O)c1ccccc1OC(C)=O"})))
        self.assertEqual(checks["Ligand SMILES"], AGREES)

    def test_a_different_molecule_differs(self):
        checks = verdicts(source().check_row(row(**{"Ligand SMILES": "CCO"})))
        self.assertEqual(checks["Ligand SMILES"], DIFFERS)

    def test_unreadable_smiles_is_skipped_rather_than_a_difference(self):
        checks = verdicts(source().check_row(row(**{"Ligand SMILES": "not a smiles"})))
        self.assertEqual(checks["Ligand SMILES"], SKIPPED)


class MissingDataTest(unittest.TestCase):
    def test_a_field_the_input_never_claimed_is_not_a_problem(self):
        checks = source().check_row(row(**{"Ligand Molecular Formula": ""}))
        found = [c for c in checks if c.field == "Ligand Molecular Formula"][0]
        self.assertEqual(found.verdict, NOT_CLAIMED)
        self.assertFalse(found.is_problem)
        self.assertEqual(found.authoritative, "C9H8O4", "PubChem's value is still shown")

    def test_a_row_with_no_inchikey_is_not_checked_at_all(self):
        """Guessing a compound from its name is how the wrong molecule gets
        validated as correct."""
        self.assertEqual(source().check_row(row(**{"Ligand InChIKey": ""})), [])

    def test_an_unknown_compound_is_unavailable_not_agreement(self):
        found = PubChemSource(FakeHttp(None)).check_row(row())
        self.assertEqual(found[0].verdict, UNAVAILABLE)
        self.assertFalse(found[0].is_problem)

    def test_a_transport_failure_is_also_unavailable(self):
        http = FakeHttp(error=RuntimeError("HTTP 503"))
        self.assertEqual(PubChemSource(http).check_row(row())[0].verdict, UNAVAILABLE)


class CachingTest(unittest.TestCase):
    def test_a_compound_is_looked_up_once(self):
        """The historical run has 18,932 pairs built from 2,171 distinct
        ligands; asking about each one nine times over would be slow and
        rude in equal measure."""
        http = FakeHttp(ASPIRIN)
        pubchem = PubChemSource(http)
        for _ in range(9):
            pubchem.check_row(row())
        self.assertEqual(len(http.requested), 1)


class FrameTest(unittest.TestCase):
    def test_distinct_compounds_are_checked_once_each(self):
        import pandas as pd

        frame = pd.DataFrame([row(), row(), row(**{"Ligand InChIKey": ""})])
        http = FakeHttp(ASPIRIN)
        findings = check_frame(frame, PubChemSource(http))
        self.assertEqual(list(findings), [ASPIRIN_KEY])
        self.assertEqual(len(http.requested), 1)

    def test_a_limit_stops_early(self):
        import pandas as pd

        frame = pd.DataFrame([row(**{"Ligand InChIKey": f"KEY{i}"}) for i in range(5)])
        findings = check_frame(frame, PubChemSource(FakeHttp(ASPIRIN)), limit=2)
        self.assertEqual(len(findings), 2)


if __name__ == "__main__":
    unittest.main()
