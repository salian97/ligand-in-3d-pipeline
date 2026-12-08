"""
Tests for the structure-retrieval stage.

No network. A fake source stands in for PDBe/AlphaFold/SWISS-MODEL, so what
is tested here is the stage's own behaviour -- caching, resumption,
provenance and failure handling -- rather than the parsing, which
tests/test_structures.py covers against recorded real payloads.

Run from the repository root, inside this project's venv:

    python -m unittest tests.test_retrieve -v
"""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline.connectors.structures import StructureHit, StructureSource
from ln3d_pipeline.retrieve import (
    RetrievalResult,
    cached_structure,
    load_manifest,
    looks_like_accession,
    manifest_row,
    retrieve_one,
    summarise,
    targets_from_run,
    write_manifest,
)
from ln3d_pipeline.schema import TARGET_ID_COLUMN

INPUT_CSV = (
    "Ligand ID,Target ID,Target Sequence\n"
    "DB1,P00698,KVFGRCELAA\n"
    "DB2,P00698,KVFGRCELAA\n"          # same target twice
    "DB3,P00519,MLEICLKLVG\n"
    "DB4,PDB-1MEL-2,KVFGRCELAA\n"      # not an accession
)


class FakeSource(StructureSource):
    """One source, one hit, counting how often it is asked."""

    name = "fake"
    role = "a stand-in"
    rank = 1

    def __init__(self, hit=None, fail=False):
        self.hit = hit
        self.fail = fail
        self.finds = 0
        self.downloads = 0

    def find(self, accession):
        self.finds += 1
        if self.fail:
            raise RuntimeError("service is down")
        return [self.hit] if self.hit else []

    def download(self, hit):
        self.downloads += 1
        return b"data_fake\n#\n"


def a_hit(**kw):
    defaults = dict(source="fake", identifier="1abc_A", url="https://example.invalid/1abc.cif",
                    format="cif", method="X-ray diffraction", resolution=1.5,
                    uniprot_range=(1, 10), retrieved="2026-12-08")
    defaults.update(kw)
    return StructureHit(**defaults)


class AccessionTest(unittest.TestCase):
    def test_uniprot_accessions_are_recognised(self):
        for accession in ("P00698", "P00519", "Q9Y6K9", "A0A024R161"):
            self.assertTrue(looks_like_accession(accession), accession)

    def test_other_identifiers_are_not(self):
        """The example database's `PDB-1MEL-2` has no accession to look up,
        and guessing one would retrieve the wrong protein."""
        for other in ("PDB-1MEL-2", "", "lysozyme", "1MEL"):
            self.assertFalse(looks_like_accession(other), other)


class TargetsFromRunTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.run_dir = Path(self._tmp.name)
        (self.run_dir / "input.csv").write_text(INPUT_CSV)

    def tearDown(self):
        self._tmp.cleanup()

    def test_each_target_appears_once_however_many_pairs_use_it(self):
        """A structure is a property of the target, and the historical run
        has 18,932 pairs across far fewer targets."""
        targets = targets_from_run(self.run_dir)
        self.assertEqual(sorted(targets), ["P00519", "P00698", "PDB-1MEL-2"])

    def test_the_sequence_comes_along(self):
        self.assertEqual(targets_from_run(self.run_dir)["P00519"], "MLEICLKLVG")

    def test_a_run_without_input_csv_says_what_to_do(self):
        empty = Path(self._tmp.name) / "elsewhere"
        empty.mkdir()
        with self.assertRaises(FileNotFoundError) as caught:
            targets_from_run(empty)
        self.assertIn("generate_yamls", str(caught.exception))


class RetrieveOneTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.cache = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_structure_is_downloaded_and_written(self):
        source = FakeSource(a_hit())
        result = retrieve_one("P00698", "KVFGRCELAA", self.cache, [source])
        self.assertEqual(result.status, "ok")
        self.assertTrue(result.path.exists())
        self.assertEqual(result.path.name, "P00698.cif")
        self.assertEqual(source.downloads, 1)

    def test_no_partial_file_is_left_behind(self):
        """Writing in place would let an interrupted run leave a truncated
        file that the next run then trusts as cached."""
        retrieve_one("P00698", "KVFGRCELAA", self.cache, [FakeSource(a_hit())])
        self.assertEqual(list(self.cache.glob("*.partial")), [])

    def test_a_target_with_no_accession_is_reported_not_guessed(self):
        source = FakeSource(a_hit())
        result = retrieve_one("PDB-1MEL-2", "KVFGRCELAA", self.cache, [source])
        self.assertEqual(result.status, "no_accession")
        self.assertEqual(source.finds, 0, "it should not ask about a non-accession")

    def test_a_target_nobody_has_solved_is_not_found(self):
        result = retrieve_one("P00698", "KVFGRCELAA", self.cache, [FakeSource(None)])
        self.assertEqual(result.status, "not_found")

    def test_a_dead_service_is_a_status_not_an_exception(self):
        """One unreachable service must not stop a run of thousands."""
        result = retrieve_one("P00698", "KVFGRCELAA", self.cache, [FakeSource(fail=True)])
        self.assertTrue(result.status.startswith("not_found") or
                        result.status.startswith("failed"))
        self.assertFalse(result.ok)


class ResumeTest(unittest.TestCase):
    """What a second run does, which is where provenance was being lost."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.cache = Path(self._tmp.name)
        (self.cache / "P00698.cif").write_text("data_x\n")

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_cached_file_with_recorded_provenance_is_not_fetched_again(self):
        source = FakeSource(a_hit())
        result = retrieve_one("P00698", "KVFGRCELAA", self.cache, [source],
                              recorded={"source": "pdb", "identifier": "2vb1_A"})
        self.assertEqual(result.status, "cached")
        self.assertEqual(source.finds, 0)
        self.assertEqual(source.downloads, 0)

    def test_a_cached_file_with_no_provenance_is_resolved_again(self):
        """A coordinate file nobody can trace to a service and an entry is
        not a usable scientific result. The lookup is repeated to restore
        the record -- but the file is not downloaded twice."""
        source = FakeSource(a_hit())
        result = retrieve_one("P00698", "KVFGRCELAA", self.cache, [source], recorded=None)
        self.assertEqual(result.status, "ok")
        self.assertIsNotNone(result.hit)
        self.assertEqual(source.finds, 1, "it re-resolved to restore provenance")
        self.assertEqual(source.downloads, 0, "but did not re-download the coordinates")


class ManifestTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.path = Path(self._tmp.name) / "structures.csv"

    def tearDown(self):
        self._tmp.cleanup()

    def test_provenance_is_written(self):
        result = RetrievalResult("P00698", "ok", hit=a_hit(), path=Path("/x/P00698.cif"))
        write_manifest([result], self.path)
        row = load_manifest(self.path)["P00698"]
        self.assertEqual(row["source"], "fake")
        self.assertEqual(row["identifier"], "1abc_A")
        self.assertEqual(row["resolution"], "1.5")

    def test_a_rerun_does_not_erase_where_a_structure_came_from(self):
        """The regression this merge exists for. A cached result carries no
        hit, so its row would be written with empty source, identifier and
        resolution -- re-running retrieval would wipe the record of where
        every structure came from, which is the one thing the manifest is
        for."""
        write_manifest(
            [RetrievalResult("P00698", "ok", hit=a_hit(), path=Path("/x/P00698.cif"))],
            self.path,
        )
        previous = load_manifest(self.path)

        write_manifest(
            [RetrievalResult("P00698", "cached", path=Path("/x/P00698.cif"))],
            self.path, previous,
        )

        row = load_manifest(self.path)["P00698"]
        self.assertEqual(row["status"], "cached", "this run's status wins")
        self.assertEqual(row["source"], "fake", "but the provenance survives")
        self.assertEqual(row["identifier"], "1abc_A")
        self.assertEqual(row["resolution"], "1.5")

    def test_an_unchecked_fit_is_labelled_rather_than_left_blank(self):
        write_manifest([RetrievalResult("P1", "ok", hit=a_hit(query_match=None))], self.path)
        self.assertEqual(load_manifest(self.path)["P1"]["query_match"], "unchecked")

    def test_a_missing_manifest_loads_as_empty(self):
        self.assertEqual(load_manifest(self.path), {})

    def test_a_row_without_a_hit_still_records_its_status(self):
        row = manifest_row(RetrievalResult("PDB-1MEL-2", "no_accession"))
        self.assertEqual(row[TARGET_ID_COLUMN], "PDB-1MEL-2")
        self.assertEqual(row["status"], "no_accession")


class SummaryTest(unittest.TestCase):
    def test_cached_targets_are_still_attributed_to_their_source(self):
        """Without this a resumed run shows an empty 'Retrieved' table,
        which reads as though nothing had been found."""
        results = [RetrievalResult("P00698", "cached", path=Path("/x.cif"))]
        previous = {"P00698": {"source": "pdb", "query_coverage": "1.0"}}
        statuses, sources, poor = summarise(results, previous)
        self.assertEqual(sources, {"pdb": 1})
        self.assertEqual(statuses, {"cached": 1})
        self.assertEqual(poor, 0)

    def test_poor_coverage_is_counted_from_the_record_too(self):
        results = [RetrievalResult("P00519", "cached", path=Path("/x.cif"))]
        previous = {"P00519": {"source": "pdb", "query_coverage": "0.4487"}}
        _, _, poor = summarise(results, previous)
        self.assertEqual(poor, 1)

    def test_a_failure_reason_is_collapsed_to_its_kind(self):
        results = [RetrievalResult("P1", "failed: download: timeout")]
        statuses, _, _ = summarise(results)
        self.assertEqual(statuses, {"failed": 1})


class CachedStructureTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.cache = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_either_format_counts_as_cached(self):
        (self.cache / "P1.pdb").write_text("ATOM\n")
        self.assertIsNotNone(cached_structure(self.cache, "P1"))

    def test_an_empty_file_does_not_count(self):
        """A zero-byte file is what an interrupted download leaves."""
        (self.cache / "P1.cif").write_text("")
        self.assertIsNone(cached_structure(self.cache, "P1"))

    def test_an_unrelated_suffix_is_ignored(self):
        (self.cache / "P1.json").write_text("{}")
        self.assertIsNone(cached_structure(self.cache, "P1"))


if __name__ == "__main__":
    unittest.main()


class NoDownloadTest(unittest.TestCase):
    """Surveying what exists without fetching it."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.cache = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_hit_is_recorded_without_fetching_coordinates(self):
        source = FakeSource(a_hit())
        result = retrieve_one("P00698", "", self.cache, [source], download=False)
        self.assertEqual(result.status, "found")
        self.assertIsNotNone(result.hit)
        self.assertEqual(source.downloads, 0)
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_found_counts_as_success_for_the_exit_code(self):
        self.assertTrue(RetrievalResult("P1", "found", hit=a_hit()).ok)

    def test_provenance_is_still_written(self):
        """The manifest is the entire point of a survey."""
        result = retrieve_one("P00698", "", self.cache, [FakeSource(a_hit())],
                              download=False)
        row = manifest_row(result)
        self.assertEqual(row["source"], "fake")
        self.assertEqual(row["identifier"], "1abc_A")
        self.assertEqual(row["path"], "", "nothing was written, so no path")


class FakeUniProt:
    """Stands in for UniProtSource, counting lookups."""

    def __init__(self, sequence=None):
        self.sequence_value = sequence
        self.asked = []

    def sequence(self, accession):
        self.asked.append(accession)
        return self.sequence_value


class QuerySourceTest(unittest.TestCase):
    """Which sequence the structure's fit was judged against.

    The 2,790-target survey of 2026-12-08 reported `query_match: unchecked`
    for all 2,763 hits, because its input was built from the run ledger --
    which stores pairs, not sequences. The fit check was correct and simply
    had nothing to compare. This is the fallback that gives it something.
    """

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.cache = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_declared_sequence_is_used_and_the_fallback_stays_out_of_it(self):
        """The input's own sequence is what the run will model, so it wins.

        The hit carries its own sequence here deliberately, so that
        `_reference_for` short-circuits: otherwise UniProt is consulted
        anyway, legitimately, to get the residue numbering the PDB path
        needs, and the fallback could not be told apart from it.
        """
        uniprot = FakeUniProt("MLEICLKLVG")
        hit = a_hit(sequence="KVFGRCELAA")
        result = retrieve_one("P00698", "KVFGRCELAA", self.cache,
                              [FakeSource(hit)], uniprot, download=False)
        self.assertEqual(result.query_source, "input")
        self.assertEqual(uniprot.asked, [], "the declared sequence needs no fallback")

    def test_a_missing_sequence_falls_back_to_the_canonical_entry(self):
        uniprot = FakeUniProt("KVFGRCELAA")
        result = retrieve_one("P00698", "", self.cache,
                              [FakeSource(a_hit())], uniprot, download=False)
        self.assertEqual(result.query_source, "uniprot")
        self.assertIn("P00698", uniprot.asked)

    def test_the_manifest_says_which_sequence_was_judged_against(self):
        """An 'exact' fit against a canonical entry and an 'exact' fit against
        the construct being modelled are different claims, and the verdict
        alone cannot tell them apart."""
        uniprot = FakeUniProt("KVFGRCELAA")
        result = retrieve_one("P00698", "", self.cache,
                              [FakeSource(a_hit())], uniprot, download=False)
        self.assertEqual(manifest_row(result)["query_source"], "uniprot")

    def test_a_target_uniprot_does_not_know_is_still_retrieved(self):
        """An unknown accession makes the fit uncheckable, not the structure
        unusable."""
        result = retrieve_one("P00698", "", self.cache,
                              [FakeSource(a_hit())], FakeUniProt(None), download=False)
        self.assertEqual(result.status, "found")
        self.assertEqual(result.query_source, "")
        self.assertEqual(manifest_row(result)["query_match"], "unchecked")
