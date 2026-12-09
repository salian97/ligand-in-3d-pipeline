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


HADDOCK3_VENV = Path(
    __import__("ln3d_pipeline.config.cluster_settings", fromlist=["x"]).HADDOCK3_VENV
).expanduser()
HAVE_PDB_FROMCIF = (HADDOCK3_VENV / "bin" / "pdb_fromcif").is_file()
SMOKE_PDB = Path.home() / "scratch/af2-smoke/out/0__MONOMER/ranked_0.pdb"


class FormatDetectionTest(unittest.TestCase):
    """Format is decided by content, never by suffix.

    A suffix is a claim; the bytes are the fact. A mislabelled mmCIF
    reaching HADDOCK3 would parse to zero atoms rather than failing, so
    docking would run against nothing.
    """

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_an_mmcif_is_recognised_even_when_named_pdb(self):
        path = self.work / "lying.pdb"
        path.write_text("data_XYZ\n#\nloop_\n_atom_site.group_PDB\nATOM\n")
        self.assertTrue(S.looks_like_mmcif(path))

    def test_a_pdb_is_recognised_even_when_named_cif(self):
        path = self.work / "lying.cif"
        path.write_text("ATOM      1  N   ALA A   1      0.0  0.0  0.0\n")
        self.assertFalse(S.looks_like_mmcif(path))


@unittest.skipUnless(HAVE_PDB_FROMCIF, "haddock3 virtualenv not installed")
@unittest.skipUnless(SMOKE_PDB.is_file(), "no structure to convert")
class RealConversionTest(unittest.TestCase):
    """Conversion goes through HADDOCK3's own pdb_fromcif.

    Against a genuine mmCIF rather than a hand-written stub, because the
    format is fiddly enough that a stub would prove only that the stub
    parses.
    """

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)
        from Bio.PDB import PDBParser, MMCIFIO
        structure = PDBParser(QUIET=True).get_structure("x", str(SMOKE_PDB))
        writer = MMCIFIO()
        writer.set_structure(structure)
        self.cif = self.work / "folded.cif"
        writer.save(str(self.cif))

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_cif_entering_the_cache_comes_out_as_pdb(self):
        """The cache's single invariant: everything in it is ready to dock."""
        cache = self.work / "structures"
        S.store(cache, "k1", self.cif, S.FROM_PREDICTION)
        cached = S.cache_paths(cache, "k1")[0].read_text()
        self.assertFalse(S.looks_like_mmcif(S.cache_paths(cache, "k1")[0]))
        self.assertGreater(cached.count("\nATOM"), 100)

    def test_the_original_format_is_recorded(self):
        import json
        cache = self.work / "structures"
        S.store(cache, "k1", self.cif, S.FROM_PREDICTION)
        note = json.loads(S.cache_paths(cache, "k1")[1].read_text())
        self.assertEqual(note["original_format"], "cif")

    def test_a_pdb_is_stored_unchanged(self):
        """Converting an already-usable file risks losing information for
        no gain."""
        cache = self.work / "structures"
        S.store(cache, "k2", SMOKE_PDB, S.FROM_INPUT)
        self.assertEqual(
            S.cache_paths(cache, "k2")[0].read_bytes(), SMOKE_PDB.read_bytes()
        )

    def test_a_cif_with_no_atoms_is_refused(self):
        """A conversion yielding no atoms is worse than a failed one: the
        file exists, docking runs, and there is nothing to dock."""
        empty = self.work / "empty.cif"
        empty.write_text("data_NOTHING\n#\n_entry.id NOTHING\n")
        with self.assertRaises(S.StructureUnavailable):
            S.store(self.work / "structures", "k3", empty, S.FROM_RETRIEVAL)


class ProvisionStageTest(unittest.TestCase):
    """The login-node stage that runs between Stage A and MSA precompute.

    That slot is forced, not chosen: retrieval needs internet and Stage A
    runs on a compute node without any, while the YAMLs written here need
    MSAs and precompute runs afterwards.
    """

    HEAVY = "QVQLVESGGGLVQPGGSLRLSCAAS"
    LIGHT = "DIQMTQSPSSLSASVGDRVTITC"
    ANTIGEN = "MKVLWAALLVTFLAGCAKAKAVLVPVLYLLVCAAGL"

    def setUp(self):
        import csv
        self._tmp = TemporaryDirectory()
        self.run_dir = Path(self._tmp.name)
        (self.run_dir / "yamls").mkdir()
        with open(self.run_dir / "input.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Ligand ID", "Ligand Type", "Ligand Sequence",
                             "Target ID", "Target Sequence", "Epitope Residues"])
            # Routed to HADDOCK3: paired antibody WITH an epitope.
            writer.writerow(["AB1", "antibody", f"{self.HEAVY}|{self.LIGHT}",
                             "P1", self.ANTIGEN, "12-18"])
            # Routed to Boltz-2: no epitope. Needs no provisioning.
            writer.writerow(["AB2", "antibody", f"{self.HEAVY}|{self.LIGHT}",
                             "P2", self.ANTIGEN, ""])
            # Routed to Boltz-2: an ordinary small molecule.
            writer.writerow(["SM1", "small_molecule", "", "P3", self.ANTIGEN, ""])

    def tearDown(self):
        self._tmp.cleanup()

    def test_only_docking_rows_need_structures(self):
        import csv
        with open(self.run_dir / "input.csv", newline="") as handle:
            rows = list(csv.DictReader(handle))
        wanted = S.rows_needing_structures(rows)
        self.assertEqual([r["Ligand ID"] for r in wanted], ["AB1"],
                         "only the row that reaches HADDOCK3 needs coordinates")

    def test_folding_cases_are_written_for_both_partners(self):
        report = S.provision(self.run_dir, retrieve=False)
        self.assertEqual(report["rows"], 1)
        self.assertEqual(report["folding"], 2, "antibody and antigen")
        written = sorted((self.run_dir / "yamls").rglob("*.yaml"))
        self.assertEqual(len(written), 2)

    def test_a_folding_case_is_a_valid_ligand_free_boltz_case(self):
        import yaml
        S.provision(self.run_dir, retrieve=False)
        for path in (self.run_dir / "yamls").rglob("*.yaml"):
            case = yaml.safe_load(path.read_text())
            self.assertIn("sequences", case)
            self.assertNotIn("properties", case,
                             "no binder, so no affinity block")
            for entity in case["sequences"]:
                self.assertIn("protein", entity)

    def test_a_case_is_named_by_its_structure_key(self):
        """So folded output lands back under the name the docking step
        looks it up by, with no second mapping to keep in step."""
        from ln3d_pipeline.schema import parse_case_stem

        S.provision(self.run_dir, retrieve=False)
        stems = [p.stem for p in (self.run_dir / "yamls").rglob("*.yaml")]
        for stem in stems:
            case = parse_case_stem(stem)
            self.assertIsNotNone(case, f"{stem} must parse as a case")
            self.assertTrue(case.is_apo, "a folding case has nothing bound")
        keys = {parse_case_stem(s).target_id for s in stems}
        self.assertEqual(
            keys,
            {S.structure_key([self.HEAVY, self.LIGHT]),
             S.structure_key([self.ANTIGEN])},
        )

    def test_the_antibody_keeps_its_chain_order(self):
        """heavy|light folded as light|heavy would give swapped chain ids,
        and the restraints would then name the wrong segid."""
        import yaml
        S.provision(self.run_dir, retrieve=False)
        key = S.structure_key([self.HEAVY, self.LIGHT])
        path = next(p for p in (self.run_dir / "yamls").rglob("*.yaml")
                    if p.stem.endswith(key))
        case = yaml.safe_load(path.read_text())
        self.assertEqual(case["sequences"][0]["protein"]["sequence"], self.HEAVY)
        self.assertEqual(case["sequences"][1]["protein"]["sequence"], self.LIGHT)

    def test_folding_subdirs_are_registered_for_stage_b(self):
        import csv
        S.provision(self.run_dir, retrieve=False)
        with open(self.run_dir / "subdirectory_key.csv", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertTrue(rows)
        for row in rows:
            self.assertTrue(row["subdir_code"].startswith(S.PREFOLD_SUBDIR_PREFIX))
            self.assertEqual(row["backend"], "boltz",
                             "folding is Boltz-2's job, and this is also what "
                             "makes the farm ordering hold docking behind it")

    def test_folding_chains_reach_the_msa_work_list(self):
        """A chain missing from protein_chains.csv is a chain Boltz gets
        with no alignment, on a node that cannot build one."""
        import csv
        from ln3d_pipeline.framework.msa_handler import msa_key

        S.provision(self.run_dir, retrieve=False)
        with open(self.run_dir / "protein_chains.csv", newline="") as handle:
            keys = {r["msa_key"] for r in csv.DictReader(handle)}
        for chain in (self.HEAVY, self.LIGHT, self.ANTIGEN):
            self.assertIn(msa_key(chain), keys)

    def test_running_twice_does_not_duplicate_registrations(self):
        import csv
        S.provision(self.run_dir, retrieve=False)
        S.provision(self.run_dir, retrieve=False)
        with open(self.run_dir / "subdirectory_key.csv", newline="") as handle:
            codes = [r["subdir_code"] for r in csv.DictReader(handle)]
        self.assertEqual(len(codes), len(set(codes)))

    def test_an_input_with_no_docking_rows_does_nothing(self):
        import csv
        with open(self.run_dir / "input.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Ligand ID", "Ligand Type", "Ligand Sequence",
                             "Target ID", "Target Sequence"])
            writer.writerow(["SM1", "small_molecule", "", "P3", self.ANTIGEN])
        report = S.provision(self.run_dir, retrieve=False)
        self.assertEqual(report["folding"], 0)
        self.assertEqual(list((self.run_dir / "yamls").rglob("*.yaml")), [])

    def test_a_supplied_structure_is_not_folded(self):
        import csv
        given = self.run_dir / "mine.pdb"
        given.write_text("ATOM      1  N   ALA A   1      0.0  0.0  0.0\n")
        with open(self.run_dir / "input.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Ligand ID", "Ligand Type", "Ligand Sequence",
                             "Target ID", "Target Sequence", "Epitope Residues",
                             "Target Structure"])
            writer.writerow(["AB1", "antibody", f"{self.HEAVY}|{self.LIGHT}",
                             "P1", self.ANTIGEN, "12-18", str(given)])
        report = S.provision(self.run_dir, retrieve=False)
        self.assertEqual(report["folding"], 1, "only the antibody needs folding")
