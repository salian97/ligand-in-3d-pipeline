"""
Tests for the section 2.4 structure-retrieval hierarchy.

No test here touches the network. Every fixture below is a trimmed copy of a
real response recorded on 2026-12-08, so the parsing is tested against the
shape the services actually send rather than against the shape the
documentation describes -- which is how the SWISS-MODEL `sequence` bug was
found in the first place.

Run from the repository root, inside this project's venv:

    python -m unittest tests.test_structures -v
"""

import unittest

from ln3d_pipeline.connectors.structures import (
    QUERY_MATCH_EXACT,
    QUERY_MATCH_MISMATCH,
    QUERY_MATCH_PARTIAL,
    QUERY_MATCH_SUPERSET,
    AlphaFoldStructureSource,
    HttpClient,
    PDBStructureSource,
    StructureHit,
    StructureUnavailable,
    SwissModelStructureSource,
    UniProtSource,
    check_against_query,
    resolve_structure,
)

# Hen lysozyme, the antibody target in examples/mini_databases: UniProt
# P00698 is the 147-residue precursor; the mature protein is residues 19-147,
# and that is what the example database carries.
LYSOZYME_PRECURSOR = (
    "MRSLLILVLCFLPLAALG"
    "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSR"
    "NLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"
)
LYSOZYME_MATURE = LYSOZYME_PRECURSOR[18:]

PDBE_P00698 = {
    "P00698": [
        {"pdb_id": "2vb1", "chain_id": "A", "experimental_method": "X-ray diffraction",
         "resolution": 0.65, "unp_start": 19, "unp_end": 147, "coverage": 1.0},
        {"pdb_id": "8zst", "chain_id": "A", "experimental_method": "X-ray diffraction",
         "resolution": 0.8, "unp_start": 19, "unp_end": 147, "coverage": 1.0},
    ]
}

AFDB_P00698 = [{
    "modelEntityId": "AF-P00698-F1",
    "cifUrl": "https://alphafold.ebi.ac.uk/files/AF-P00698-F1-model_v6.cif",
    "pdbUrl": "https://alphafold.ebi.ac.uk/files/AF-P00698-F1-model_v6.pdb",
    "toolUsed": "AlphaFold Monomer v2.0 pipeline",
    "globalMetricValue": 93.88,
    "sequence": LYSOZYME_PRECURSOR,
}]

SWISSMODEL_P00519 = {"result": {
    "sequence": "M" * 1130,          # the full UniProt sequence, 1130 residues
    "structures": [{
        "coordinates": "https://swissmodel.expasy.org/repository/uniprot/P00519.pdb?range=62-512",
        "template": "1opl.1.A", "from": 62, "to": 512,
        "coverage": 0.399, "identity": 99.385,
        "method": "HOMOLOGY MODELLING",
        "qmean": {"avg_local_score": 0.814, "cbeta_z_score": -0.282},
    }],
}}


class FakeHttp(HttpClient):
    """An HttpClient that answers from a dict instead of the network."""

    def __init__(self, responses=None, raises=None):
        super().__init__(sleep=lambda _: None)
        self.responses = responses or {}
        self.raises = raises or {}
        self.requested = []

    def get_json(self, url):
        self.requested.append(url)
        for fragment, error in self.raises.items():
            if fragment in url:
                raise error
        for fragment, payload in self.responses.items():
            if fragment in url:
                return payload
        raise StructureUnavailable(f"nothing stubbed for {url}")


class QueryMatchTest(unittest.TestCase):
    """The check that stops a signal peptide reaching a docking program."""

    def _hit(self, sequence):
        return StructureHit(source="afdb", identifier="x", url="u", format="cif",
                            sequence=sequence)

    def test_an_identical_sequence_is_exact(self):
        hit = check_against_query(self._hit(LYSOZYME_MATURE), LYSOZYME_MATURE)
        self.assertEqual(hit.query_match, QUERY_MATCH_EXACT)

    def test_the_real_lysozyme_case_is_flagged_not_accepted(self):
        """AlphaFold returns the 147-residue precursor for an accession whose
        mature protein is 129 residues. Silently using it would dock the
        signal peptide."""
        hit = check_against_query(self._hit(LYSOZYME_PRECURSOR), LYSOZYME_MATURE)
        self.assertEqual(hit.query_match, QUERY_MATCH_PARTIAL)
        self.assertNotEqual(hit.query_match, QUERY_MATCH_EXACT)

    def test_a_structure_shorter_than_the_query_is_distinguished(self):
        hit = check_against_query(self._hit(LYSOZYME_MATURE), LYSOZYME_PRECURSOR)
        self.assertEqual(hit.query_match, QUERY_MATCH_SUPERSET)

    def test_an_unrelated_sequence_is_a_mismatch(self):
        hit = check_against_query(self._hit("MKVLAAGIVGLNLGGS"), LYSOZYME_MATURE)
        self.assertEqual(hit.query_match, QUERY_MATCH_MISMATCH)

    def test_no_sequence_from_the_source_stays_unchecked(self):
        """'We did not look' must not read the same as 'we looked and it
        matched' -- which is why this is None and not a boolean."""
        hit = check_against_query(self._hit(None), LYSOZYME_MATURE)
        self.assertIsNone(hit.query_match)

    def test_the_original_hit_is_not_mutated(self):
        original = self._hit(LYSOZYME_PRECURSOR)
        check_against_query(original, LYSOZYME_MATURE)
        self.assertIsNone(original.query_match)


class PDBSourceTest(unittest.TestCase):
    def setUp(self):
        self.source = PDBStructureSource(FakeHttp({"best_structures": PDBE_P00698}))

    def test_hits_come_back_in_the_order_the_service_ranked_them(self):
        hits = self.source.find("P00698")
        self.assertEqual([h.identifier for h in hits], ["2vb1_A", "8zst_A"])

    def test_the_uniprot_range_is_recorded(self):
        """19-147, not 1-147: this is the service telling us the solved
        structure omits the signal peptide."""
        self.assertEqual(self.source.find("P00698")[0].uniprot_range, (19, 147))

    def test_resolution_and_method_survive(self):
        hit = self.source.find("P00698")[0]
        self.assertEqual(hit.resolution, 0.65)
        self.assertEqual(hit.method, "X-ray diffraction")
        self.assertTrue(hit.is_experimental)

    def test_an_accession_with_no_structures_is_empty_not_an_error(self):
        source = PDBStructureSource(FakeHttp({}))
        self.assertEqual(source.find("Q99999"), [])


class AlphaFoldSourceTest(unittest.TestCase):
    def setUp(self):
        self.source = AlphaFoldStructureSource(FakeHttp({"prediction": AFDB_P00698}))

    def test_the_url_comes_from_the_api_not_a_guessed_version(self):
        """The model version advances -- P00698 is on v6. A constructed
        '..._v4.cif' URL would fetch a superseded model or 404."""
        self.assertIn("model_v6.cif", self.source.find("P00698")[0].url)

    def test_plddt_is_carried_as_confidence(self):
        self.assertEqual(self.source.find("P00698")[0].confidence, 93.88)

    def test_the_sequence_is_carried_so_fit_can_be_checked(self):
        self.assertEqual(self.source.find("P00698")[0].sequence, LYSOZYME_PRECURSOR)


class SwissModelSourceTest(unittest.TestCase):
    def setUp(self):
        self.source = SwissModelStructureSource(FakeHttp({"repository": SWISSMODEL_P00519}))

    def test_identity_is_normalised_from_percent_to_a_fraction(self):
        """The service sends 99.385; every other source reports a fraction,
        so one field must not mean two things."""
        self.assertAlmostEqual(self.source.find("P00519")[0].identity, 0.99385)

    def test_coverage_is_left_alone_because_it_is_already_a_fraction(self):
        self.assertAlmostEqual(self.source.find("P00519")[0].coverage, 0.399)

    def test_confidence_is_qmeandisco_not_gmqe(self):
        self.assertAlmostEqual(self.source.find("P00519")[0].confidence, 0.814)

    def test_the_reference_sequence_is_not_passed_off_as_the_models(self):
        """The regression this source was rewritten for. SWISS-MODEL's
        `sequence` is the full 1130-residue UniProt entry; this model covers
        residues 62-512. Carrying it through would make check_against_query
        report an exact match for a model covering 40% of the target."""
        hit = self.source.find("P00519")[0]
        self.assertIsNone(hit.sequence)

        checked = check_against_query(hit, "M" * 1130)
        self.assertIsNone(checked.query_match, "must stay unchecked, not claim a match")
        self.assertEqual(checked.uniprot_range, (62, 512), "fit is judged from this instead")


class HierarchyTest(unittest.TestCase):
    """Section 2.4's preference order, which is categorical rather than scored."""

    def _sources(self, **stubs):
        http = FakeHttp(stubs)
        return [PDBStructureSource(http), AlphaFoldStructureSource(http),
                SwissModelStructureSource(http)]

    def test_an_experimental_structure_beats_a_confident_prediction(self):
        """0.65 A X-ray wins over pLDDT 93.88. The preference is not a
        comparison of those two numbers -- they are not comparable."""
        hit = resolve_structure("P00698", LYSOZYME_MATURE, self._sources(
            best_structures=PDBE_P00698, prediction=AFDB_P00698))
        self.assertEqual(hit.source, "pdb")

    def test_it_falls_through_to_alphafold_when_nothing_is_solved(self):
        hit = resolve_structure("P00698", LYSOZYME_MATURE,
                                self._sources(prediction=AFDB_P00698))
        self.assertEqual(hit.source, "afdb")

    def test_it_falls_through_again_to_swiss_model(self):
        hit = resolve_structure("P00519", "", self._sources(repository=SWISSMODEL_P00519))
        self.assertEqual(hit.source, "swissmodel")

    def test_nothing_anywhere_is_none_rather_than_a_raise(self):
        self.assertIsNone(resolve_structure("Q99999", "", self._sources()))

    def test_a_dead_service_does_not_stop_the_hierarchy(self):
        """One service being down should degrade the result, not fail the run."""
        http = FakeHttp({"prediction": AFDB_P00698},
                        raises={"best_structures": RuntimeError("PDBe is down")})
        sources = [PDBStructureSource(http), AlphaFoldStructureSource(http)]
        hit = resolve_structure("P00698", LYSOZYME_MATURE, sources)
        self.assertEqual(hit.source, "afdb")

    def test_the_winning_hit_arrives_already_checked_against_the_query(self):
        hit = resolve_structure("P00698", LYSOZYME_MATURE,
                                self._sources(prediction=AFDB_P00698))
        self.assertEqual(hit.query_match, QUERY_MATCH_PARTIAL)


class _FakeRequests:
    """Shared fake transport. A mixin rather than a base TestCase: making
    one suite inherit another re-runs every parent test under the child's
    name, which quietly doubles the count and hides which one failed."""


    class _Response:
        def __init__(self, status, headers=None):
            self.status_code = status
            self.content = b"data"
            self.text = "data"
            self.headers = headers or {}

        def json(self):
            return {"ok": True}

    def setUp(self):
        # Save whatever `requests` is, real or absent, and put it back in
        # tearDown. Popping it instead would leave the next `import requests`
        # building a second module object, which is the kind of cross-test
        # interference that shows up later as an unrelated flaky failure.
        import sys
        self._sentinel = object()
        self._saved = sys.modules.get("requests", self._sentinel)

    def tearDown(self):
        import sys
        if self._saved is self._sentinel:
            sys.modules.pop("requests", None)
        else:
            sys.modules["requests"] = self._saved

    def _client_returning(self, statuses, response_headers=None, slept=None):
        client = HttpClient(retries=3, backoff=0,
                            sleep=(slept.append if slept is not None else (lambda _: None)))
        remaining = list(statuses)
        calls = []

        def fake_get(url, params=None, timeout=None, headers=None):
            calls.append(headers)
            return self._Response(remaining.pop(0), response_headers)

        import sys
        import types
        module = types.ModuleType("requests")
        module.get = fake_get
        sys.modules["requests"] = module
        return client, calls


class HttpPolicyTest(_FakeRequests, unittest.TestCase):
    """Retry behaviour, tested without sleeping or reaching the network."""

    def test_a_404_means_this_source_has_nothing(self):
        client, _ = self._client_returning([404])
        with self.assertRaises(StructureUnavailable):
            client.get_json("https://example.invalid/x")

    def test_a_server_error_is_retried_then_succeeds(self):
        client, calls = self._client_returning([503, 200])
        self.assertEqual(client.get_json("https://example.invalid/x"), {"ok": True})
        self.assertEqual(len(calls), 2)

    def test_a_client_error_is_not_retried(self):
        """A 400 means the request was wrong; sending it again cannot help."""
        client, calls = self._client_returning([400, 200])
        with self.assertRaises(RuntimeError):
            client.get_json("https://example.invalid/x")
        self.assertEqual(len(calls), 1)

    def test_the_user_agent_identifies_the_software_and_nobody_else(self):
        client, calls = self._client_returning([200])
        client.get_json("https://example.invalid/x")
        agent = calls[0]["User-Agent"]
        self.assertIn("ln3d-pipeline", agent)
        self.assertNotIn("@", agent, "no contact address goes to a public service")


if __name__ == "__main__":
    unittest.main()


class RangeBasedFitTest(unittest.TestCase):
    """Judging fit when the service sends a range instead of a sequence.

    This is the path that matters. PDBe's best_structures returns no amino
    acids, the hierarchy prefers experimental structures, and all 18,932
    targets in the historical run are UniProt accessions -- so before this
    existed, the fit check was dead code on essentially every real target.
    """

    def _pdb_hit(self, start, end):
        return StructureHit(source="pdb", identifier="x", url="u", format="cif",
                            uniprot_range=(start, end))

    def test_the_abl1_case_is_caught(self):
        """P00519 is 1130 residues; the best solved structure spans 6-512.
        Handing that over unflagged means docking against a protein with
        more than half of itself missing."""
        hit = check_against_query(self._pdb_hit(6, 512), "A" * 1130, "A" * 1130)
        self.assertEqual(hit.query_match, QUERY_MATCH_SUPERSET)
        self.assertAlmostEqual(hit.query_coverage, 507 / 1130, places=4)

    def test_a_structure_spanning_the_whole_query_is_exact(self):
        hit = check_against_query(self._pdb_hit(1, 187), "A" * 187, "A" * 187)
        self.assertEqual(hit.query_match, QUERY_MATCH_EXACT)
        self.assertEqual(hit.query_coverage, 1.0)

    def test_the_mature_protein_is_located_inside_the_precursor(self):
        """The arithmetic only works once the query is placed in UniProt
        numbering. Lysozyme's mature protein is residues 19-147 of P00698,
        and PDBe reports 2vb1 as spanning exactly that -- so this is a full
        match, not a partial one, despite query and reference differing."""
        hit = check_against_query(
            self._pdb_hit(19, 147), LYSOZYME_MATURE, LYSOZYME_PRECURSOR)
        self.assertEqual(hit.query_match, QUERY_MATCH_EXACT)
        self.assertEqual(hit.query_coverage, 1.0)

    def test_a_structure_covering_more_than_the_query_is_distinguished(self):
        """Full coverage of the query, but the structure carries extra --
        a different situation from an exact span, and a different decision."""
        hit = check_against_query(
            self._pdb_hit(1, 147), LYSOZYME_MATURE, LYSOZYME_PRECURSOR)
        self.assertEqual(hit.query_match, QUERY_MATCH_PARTIAL)
        self.assertEqual(hit.query_coverage, 1.0)

    def test_a_query_absent_from_the_canonical_sequence_is_a_mismatch(self):
        """An isoform, a mutant, or the wrong accession. Comparing ranges
        across two numbering schemes would be meaningless, so it does not."""
        hit = check_against_query(self._pdb_hit(1, 100), "WWWWW", "A" * 200)
        self.assertEqual(hit.query_match, QUERY_MATCH_MISMATCH)
        self.assertIsNone(hit.query_coverage)

    def test_ranges_that_do_not_overlap_are_a_mismatch(self):
        hit = check_against_query(
            self._pdb_hit(500, 600), "A" * 100, "A" * 100 + "C" * 500)
        self.assertEqual(hit.query_match, QUERY_MATCH_MISMATCH)
        self.assertEqual(hit.query_coverage, 0.0)

    def test_without_a_reference_it_stays_unchecked_rather_than_guessing(self):
        hit = check_against_query(self._pdb_hit(6, 512), "A" * 1130)
        self.assertIsNone(hit.query_match)
        self.assertIsNone(hit.query_coverage)


class UniProtSourceTest(unittest.TestCase):
    UNIPROT_P00698 = {"sequence": {"value": LYSOZYME_PRECURSOR, "length": 147}}

    def test_the_canonical_sequence_is_returned(self):
        source = UniProtSource(FakeHttp({"uniprotkb": self.UNIPROT_P00698}))
        self.assertEqual(source.sequence("P00698"), LYSOZYME_PRECURSOR)

    def test_the_answer_is_cached_per_accession(self):
        """A run resolves many pairs against the same handful of targets;
        asking a public service the same question 18,932 times would be both
        slow and rude."""
        http = FakeHttp({"uniprotkb": self.UNIPROT_P00698})
        source = UniProtSource(http)
        for _ in range(5):
            source.sequence("P00698")
        self.assertEqual(len(http.requested), 1)

    def test_a_rejected_accession_is_none_rather_than_a_raise(self):
        """UniProt answers an unknown accession with 400, not 404, so it
        cannot be told from a malformed request. None is safe because it
        means the fit stays unchecked -- never that a bad fit passes."""
        http = FakeHttp(raises={"uniprotkb": RuntimeError("HTTP 400")})
        self.assertIsNone(UniProtSource(http).sequence("NOTANACC"))

    def test_a_404_is_also_none(self):
        self.assertIsNone(UniProtSource(FakeHttp({})).sequence("Q99999"))


class ReferenceFetchingTest(unittest.TestCase):
    """The UniProt call is made only when it would change the verdict."""

    def test_a_pdb_hit_triggers_a_lookup_and_gets_a_verdict(self):
        http = FakeHttp({
            "best_structures": {"P00698": [{
                "pdb_id": "2vb1", "chain_id": "A", "resolution": 0.65,
                "experimental_method": "X-ray diffraction",
                "unp_start": 19, "unp_end": 147, "coverage": 1.0}]},
            "uniprotkb": {"sequence": {"value": LYSOZYME_PRECURSOR}},
        })
        uniprot = UniProtSource(http)
        hit = resolve_structure("P00698", LYSOZYME_MATURE,
                                [PDBStructureSource(http)], uniprot)
        self.assertEqual(hit.query_match, QUERY_MATCH_EXACT)
        self.assertTrue(any("uniprotkb" in url for url in http.requested))

    def test_an_alphafold_hit_needs_no_lookup(self):
        """It carries its own sequence, so a UniProt call would cost a
        request and change nothing."""
        http = FakeHttp({"prediction": AFDB_P00698,
                         "uniprotkb": {"sequence": {"value": LYSOZYME_PRECURSOR}}})
        hit = resolve_structure("P00698", LYSOZYME_MATURE,
                                [AlphaFoldStructureSource(http)], UniProtSource(http))
        self.assertEqual(hit.query_match, QUERY_MATCH_PARTIAL)
        self.assertFalse(any("uniprotkb" in url for url in http.requested))


class RetryAfterTest(_FakeRequests, unittest.TestCase):
    """What we do when a service tells us how long to wait.

    Measured against the real thing: UniProt answers a burst of concurrent
    requests with `429 Retry-After: 60`. Sleeping our own 2-second backoff
    instead is not a retry, it is a second violation -- and on a shared
    login node the rate limit is per IP, so the quota being spent belongs to
    everyone on the cluster.
    """

    def test_a_stated_retry_after_is_honoured_over_our_own_backoff(self):
        slept = []
        client, _ = self._client_returning(
            [429, 200], response_headers={"Retry-After": "60"}, slept=slept
        )
        client.get_json("https://example.invalid/x")
        self.assertEqual(slept, [60.0])

    def test_an_absurd_retry_after_is_capped(self):
        """A service may ask for an hour; a survey may not hang for one."""
        slept = []
        client, _ = self._client_returning(
            [429, 200], response_headers={"Retry-After": "3600"}, slept=slept
        )
        client.max_retry_after = 90.0
        client.get_json("https://example.invalid/x")
        self.assertEqual(slept, [90.0])

    def test_an_unparseable_retry_after_falls_back_to_our_backoff(self):
        slept = []
        client, _ = self._client_returning(
            [429, 200], response_headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"},
            slept=slept,
        )
        client.backoff = 2
        client.get_json("https://example.invalid/x")
        self.assertEqual(slept, [2])

    def test_a_429_is_not_permanent_but_a_400_is(self):
        """The distinction a caller needs before it caches a failure."""
        from ln3d_pipeline.connectors.structures import HttpError

        self.assertFalse(HttpError("busy", status=429).is_permanent)
        self.assertFalse(HttpError("broken", status=503).is_permanent)
        self.assertFalse(HttpError("no status at all").is_permanent)
        self.assertTrue(HttpError("bad request", status=400).is_permanent)

    def test_the_error_raised_carries_its_status(self):
        from ln3d_pipeline.connectors.structures import HttpError

        client, _ = self._client_returning([400, 200])
        with self.assertRaises(HttpError) as caught:
            client.get_json("https://example.invalid/x")
        self.assertEqual(caught.exception.status, 400)


class UniProtCachingTest(unittest.TestCase):
    """What gets remembered about a failed lookup.

    The bug this pins cost an hour of wall clock and produced a survey that
    judged almost nothing: a 429 was cached as `None`, indistinguishable
    from "UniProt has never heard of this accession", so every later lookup
    returned the cached failure without ever asking again.
    """

    class _Http:
        def __init__(self, outcomes):
            self.outcomes = list(outcomes)
            self.calls = 0

        def get_json(self, url, params=None):
            self.calls += 1
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        def get_text(self, url, params=None):
            self.calls += 1
            outcome = self.outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    def test_a_rate_limit_is_not_remembered_as_an_answer(self):
        from ln3d_pipeline.connectors.structures import HttpError, UniProtSource

        http = self._Http([
            HttpError("busy", status=429),
            {"sequence": {"value": "MKTAYIAK"}},
        ])
        uniprot = UniProtSource(http)
        self.assertIsNone(uniprot.sequence("P00698"))
        self.assertEqual(uniprot.sequence("P00698"), "MKTAYIAK",
                         "the second ask must actually reach the service")
        self.assertEqual(http.calls, 2)

    def test_an_unknown_accession_is_remembered(self):
        """UniProt answers 400 for an accession it does not recognise. That
        will be just as true next time, so asking again is waste."""
        from ln3d_pipeline.connectors.structures import HttpError, UniProtSource

        http = self._Http([HttpError("bad request", status=400)])
        uniprot = UniProtSource(http)
        self.assertIsNone(uniprot.sequence("NOTREAL"))
        self.assertIsNone(uniprot.sequence("NOTREAL"))
        self.assertEqual(http.calls, 1, "the second ask came from the cache")

    def test_a_successful_lookup_is_cached(self):
        from ln3d_pipeline.connectors.structures import UniProtSource

        http = self._Http([{"sequence": {"value": "MKTAYIAK"}}])
        uniprot = UniProtSource(http)
        self.assertEqual(uniprot.sequence("P00698"), "MKTAYIAK")
        self.assertEqual(uniprot.sequence("P00698"), "MKTAYIAK")
        self.assertEqual(http.calls, 1)


class UniProtPrefetchTest(unittest.TestCase):
    """Loading many sequences in a few requests instead of many."""

    class _Http:
        def __init__(self, text=""):
            self.text = text
            self.queries = []

        def get_text(self, url, params=None):
            self.queries.append((params or {}).get("query", ""))
            return self.text

    def test_one_request_covers_a_whole_batch(self):
        from ln3d_pipeline.connectors.structures import UniProtSource

        http = self._Http(
            "Entry\tSequence\nP00698\tMKTAYIAK\nP00519\tMLEICLKL\n"
        )
        uniprot = UniProtSource(http)
        loaded = uniprot.prefetch(["P00698", "P00519"])
        self.assertEqual(loaded, 2)
        self.assertEqual(len(http.queries), 1)
        self.assertEqual(uniprot.sequence("P00698"), "MKTAYIAK")

    def test_prefetched_sequences_cost_no_further_requests(self):
        """The whole point: the workers find a warm cache."""
        from ln3d_pipeline.connectors.structures import UniProtSource

        http = self._Http("Entry\tSequence\nP00698\tMKTAYIAK\n")
        uniprot = UniProtSource(http)
        uniprot.prefetch(["P00698"])
        before = len(http.queries)
        uniprot.sequence("P00698")
        self.assertEqual(len(http.queries), before)

    def test_it_chunks_rather_than_sending_one_enormous_query(self):
        from ln3d_pipeline.connectors.structures import UniProtSource

        http = self._Http("Entry\tSequence\n")
        uniprot = UniProtSource(http)
        uniprot.BATCH_SIZE = 10
        uniprot.prefetch([f"P{i:05d}" for i in range(25)])
        self.assertEqual(len(http.queries), 3)

    def test_a_failed_batch_is_not_evidence_about_its_accessions(self):
        """Caching None for a whole failed batch would poison 100 accessions
        at a stroke -- the original bug, multiplied."""
        from ln3d_pipeline.connectors.structures import HttpError, UniProtSource

        class Failing:
            def get_text(self, url, params=None):
                raise HttpError("busy", status=429)

        uniprot = UniProtSource(Failing())
        self.assertEqual(uniprot.prefetch(["P00698", "P00519"]), 0)
        self.assertEqual(uniprot._cache, {}, "nothing may be remembered")

    def test_an_accession_already_cached_is_not_asked_for_again(self):
        from ln3d_pipeline.connectors.structures import UniProtSource

        http = self._Http("Entry\tSequence\nP00519\tMLEICLKL\n")
        uniprot = UniProtSource(http)
        uniprot._cache["P00698"] = "MKTAYIAK"
        uniprot.prefetch(["P00698", "P00519"])
        self.assertNotIn("P00698", http.queries[0])
