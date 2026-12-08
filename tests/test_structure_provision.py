"""
Structure provisioning: the layer that lets a CPU docking farm have
coordinates produced by a GPU folding farm.

The behaviour these tests protect is mostly about *deduplication and
ordering*, because that is what makes the GPU/CPU split work at all.
"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline import structure_provision as S


def row(ligand="AB1", target="P1", ligand_seq="QVQL|DIQM", target_seq="MKVL",
        **extra):
    data = {
        "Ligand ID": ligand, "Target ID": target,
        "Ligand Sequence": ligand_seq, "Target Sequence": target_seq,
    }
    data.update(extra)
    return data


class KeyTest(unittest.TestCase):
    def test_the_same_sequence_keys_the_same(self):
        self.assertEqual(S.structure_key("QVQL"), S.structure_key(" qvql "))

    def test_chain_order_is_part_of_the_key(self):
        """heavy|light and light|heavy are different inputs.

        Boltz-2 folds them into structures with swapped chain ids, so
        merging them would hand HADDOCK3 restraints against the wrong segid
        -- which docks the wrong residues without any error.
        """
        self.assertNotEqual(
            S.structure_key(["QVQL", "DIQM"]),
            S.structure_key(["DIQM", "QVQL"]),
        )

    def test_an_empty_sequence_is_refused(self):
        with self.assertRaises(S.StructureUnavailable):
            S.structure_key("")


class PlanningTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.cache = self.work / "structures"

    def tearDown(self):
        self._tmp.cleanup()

    def _pdb(self, name="given.pdb"):
        path = self.work / name
        path.write_text("ATOM      1  N   ALA A   1      0.0 0.0 0.0\n")
        return path

    def test_with_nothing_available_every_partner_needs_folding(self):
        plan = S.plan_structures([row()], self.cache)
        self.assertTrue(plan.needs_prefold)
        self.assertEqual(len(plan.to_predict), 2)   # ligand and target

    def test_a_shared_target_is_folded_once_not_once_per_pair(self):
        """The property the whole design rests on.

        A set of antibodies against one antigen needs that antigen folded
        once. Without this the GPU cost scales with pairs rather than with
        distinct sequences, and for an antibody panel those differ by an
        order of magnitude.
        """
        rows = [row(ligand=f"AB{i}", ligand_seq=f"QVQL{i}|DIQM") for i in range(5)]
        plan = S.plan_structures(rows, self.cache)
        target_needs = [n for n in plan.to_predict.values() if n.role == S.ROLE_TARGET]
        self.assertEqual(len(target_needs), 1)
        self.assertEqual(len(target_needs[0].wanted_by), 5,
                         "all five pairs must be recorded as wanting it")

    def test_a_structure_given_in_the_input_is_used_and_not_folded(self):
        given = self._pdb()
        plan = S.plan_structures(
            [row(**{"Target Structure": str(given)})], self.cache
        )
        sources = {e.source for e in plan.resolved.values()}
        self.assertIn(S.FROM_INPUT, sources)
        roles = {n.role for n in plan.to_predict.values()}
        self.assertEqual(roles, {S.ROLE_LIGAND},
                         "only the partner with no structure should be folded")

    def test_a_path_that_does_not_exist_is_refused_rather_than_folded(self):
        """Silently folding instead would mean the user's chosen structure
        was ignored and nothing said so."""
        plan = S.plan_structures(
            [row(**{"Target Structure": "/nowhere/absent.pdb"})], self.cache
        )
        self.assertTrue(any("does not exist" in r for r in plan.refusals.values()))
        self.assertNotIn(
            S.ROLE_TARGET, {n.role for n in plan.to_predict.values()}
        )

    def test_retrieval_is_preferred_over_folding(self):
        fetched = self._pdb("fetched.pdb")
        calls = []

        def retriever(r, role):
            calls.append(role)
            return fetched if role == S.ROLE_TARGET else None

        plan = S.plan_structures([row()], self.cache, retriever=retriever)
        self.assertIn(S.ROLE_TARGET, calls)
        self.assertIn(S.FROM_RETRIEVAL, {e.source for e in plan.resolved.values()})
        self.assertEqual({n.role for n in plan.to_predict.values()}, {S.ROLE_LIGAND})

    def test_a_retrieval_that_raises_falls_through_to_folding(self):
        """Retrieval is a web service. It failing must not stop the run --
        folding is exactly the fallback that exists for it."""
        def retriever(r, role):
            raise RuntimeError("service unreachable")

        plan = S.plan_structures([row()], self.cache, retriever=retriever)
        self.assertEqual(len(plan.to_predict), 2)

    def test_a_cached_structure_is_reused_across_runs(self):
        given = self._pdb()
        key = S.structure_key(["MKVL"])
        S.store(self.cache, key, given, S.FROM_RETRIEVAL, "from an earlier run")

        plan = S.plan_structures([row()], self.cache)
        self.assertIn(key, plan.resolved)
        self.assertEqual(plan.resolved[key].source, S.FROM_RETRIEVAL,
                         "provenance must survive the round trip")

    def test_an_empty_file_is_never_cached(self):
        empty = self.work / "empty.pdb"
        empty.write_text("   \n")
        with self.assertRaises(S.StructureUnavailable):
            S.store(self.cache, "k", empty, S.FROM_INPUT)

    def test_a_damaged_sidecar_does_not_hide_the_structure(self):
        given = self._pdb()
        S.store(self.cache, "k", given, S.FROM_RETRIEVAL)
        S.cache_paths(self.cache, "k")[1].write_text("{not json")
        found = S.lookup(self.cache, "k")
        self.assertIsNotNone(found)
        self.assertTrue(found.available)

    def test_a_row_with_no_sequence_is_refused_not_silently_skipped(self):
        plan = S.plan_structures([row(target_seq="")], self.cache)
        self.assertTrue(plan.refusals)

    def test_nothing_to_fold_means_no_gpu_pass_is_needed(self):
        """The branch that decides whether a prefold farm is built at all."""
        given = self._pdb()
        rows = [row(**{"Ligand Structure": str(given),
                       "Target Structure": str(given)})]
        plan = S.plan_structures(rows, self.cache)
        self.assertFalse(plan.needs_prefold)

    def test_prefold_cases_are_keyed_so_output_lands_back_in_the_cache(self):
        plan = S.plan_structures([row()], self.cache)
        cases = S.prefold_cases(plan)
        self.assertEqual(set(cases), set(plan.to_predict))
        for key, chains in cases.items():
            self.assertEqual(S.structure_key(chains), key)


if __name__ == "__main__":
    unittest.main()


class IngestTest(unittest.TestCase):
    """Moving a folding farm's output into the cache the docking step reads."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        self.cache = self.work / "structures"
        self.folded = self.work / "prefold_out"
        self.plan = S.plan_structures([row()], self.cache)

    def tearDown(self):
        self._tmp.cleanup()

    def _fold(self, key, suffix=".pdb", content="ATOM      1  N\n"):
        out = self.folded / key
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{key}{suffix}").write_text(content)

    def test_folded_output_lands_in_the_cache_under_its_key(self):
        for key in self.plan.to_predict:
            self._fold(key)
        missing = S.ingest_prefolded(self.plan, self.folded, self.cache)
        self.assertEqual(missing, {})
        for key in self.plan.to_predict:
            found = S.lookup(self.cache, key)
            self.assertIsNotNone(found)
            self.assertEqual(found.source, S.FROM_PREDICTION)

    def test_a_structure_the_farm_never_wrote_is_reported_not_ignored(self):
        """Docking against a structure that does not exist still produces
        output, so this must stop the case rather than pass quietly."""
        keys = list(self.plan.to_predict)
        self._fold(keys[0])
        missing = S.ingest_prefolded(self.plan, self.folded, self.cache)
        self.assertEqual(set(missing), {keys[1]})
        self.assertIn("wanted it", missing[keys[1]])

    def test_an_empty_output_file_counts_as_missing(self):
        for key in self.plan.to_predict:
            self._fold(key, content="")
        missing = S.ingest_prefolded(self.plan, self.folded, self.cache)
        self.assertEqual(set(missing), set(self.plan.to_predict))

    def test_pdb_is_preferred_over_cif(self):
        """HADDOCK3 reads PDB. Taking the CIF when both exist would mean a
        conversion step that nothing performs."""
        key = list(self.plan.to_predict)[0]
        self._fold(key, suffix=".cif", content="data_x\n")
        self._fold(key, suffix=".pdb")
        S.ingest_prefolded(self.plan, self.folded, self.cache)
        self.assertIn(".pdb", S.lookup(self.cache, key).detail)

    def test_resolving_a_row_after_folding_finds_the_structure(self):
        for key in self.plan.to_predict:
            self._fold(key)
        S.ingest_prefolded(self.plan, self.folded, self.cache)
        found = S.resolve_for_row(row(), self.cache, S.ROLE_TARGET)
        self.assertTrue(found.available)

    def test_resolving_without_a_structure_raises_rather_than_returning_none(self):
        with self.assertRaises(S.StructureUnavailable) as caught:
            S.resolve_for_row(row(), self.cache, S.ROLE_TARGET)
        self.assertIn("neither given", str(caught.exception))
