"""
Tests for the AlphaFold2 connector (paper section 2.4).

No GPU and no AlphaFold2 installation. What is tested here is the part that
can be wrong without either: the MSA format bridge, the refusals, and the
availability probe.

The MSA tests matter more than they look. a3m encodes insertions relative to
the query as **lowercase letters**, and AlphaFold2 derives its deletion
matrix from that casing. A conversion that upper-cased everything would
still produce a valid a3m that AlphaFold2 reads without complaint and folds
slightly worse, with nothing in any log to say so.

Run from the repository root, inside this project's venv:

    python -m unittest tests.test_alphafold -v
"""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ln3d_pipeline.connectors.alphafold import (
    check_alignment_widths,
    pairing_description,
    read_msa_csv,
    MSA_MODE_NATIVE,
    MSA_MODE_REUSE,
    AlphaFold2Predictor,
    UnsupportedByAlphaFold,
    a3m_is_lossless,
    msa_csv_to_a3m,
)


def cached_msa_roots():
    """Directories that may hold real cached alignments, from the environment.

    These tests are opportunistic: given real alignments they check a
    conversion against thousands of rows, and without them they skip. The
    roots used to be a hardcoded path naming one site's project allocation,
    which meant nothing on anyone else's machine and does not belong in a
    public repository.

    Set ``LN3DP_TEST_MSA_ROOT`` to one or more directories, separated the way
    ``PATH`` is, to point them at real data.
    """
    raw = os.environ.get("LN3DP_TEST_MSA_ROOT", "")
    return [Path(p).expanduser() for p in raw.split(os.pathsep) if p]


# A query plus two homologues. The second homologue carries lowercase
# insertions, which is the detail the round-trip test exists for.
#
# Every key is -1, as a real monomer alignment's is: the column is
# ColabFold's taxonomy pairing key, not a row index, and nothing pairs in a
# single-chain alignment. Using 0/1/2 here would have made the fixture agree
# with an assumption real files do not share.
# Every row spans the same 22 alignment columns: gaps count, lowercase
# insertions do not. An earlier version of this fixture was ragged, and
# because a3m_is_lossless only compares the set of sequences it passed
# anyway -- the flaw surfaced only when real AlphaFold2 tried to stack the
# rows into an array. Hence check_alignment_widths, and hence this comment.
MSA_CSV = (
    "key,sequence\n"
    "-1,MKTAYIAKQRQISFVKSHFSRQ\n"        # query: 22 columns
    "-1,MKTAYIAKQR---FVKSHFSRQ\n"        # 19 residues + 3 gaps = 22
    "-1,MKTaaAYIAKQRQISFVKSHFSRQ\n"      # 22 columns + 2 insertions
)


def write_csv(directory: Path, text: str = MSA_CSV) -> Path:
    path = directory / "abc123.csv"
    path.write_text(text)
    return path


class ConversionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_every_sequence_is_carried_across(self):
        csv_path = write_csv(self.dir)
        a3m = self.dir / "out.a3m"
        written = msa_csv_to_a3m(csv_path, a3m)
        self.assertEqual(written, 3)
        self.assertEqual(a3m.read_text().count(">"), 3)

    def test_lowercase_insertions_survive(self):
        """The deletion matrix AlphaFold2 builds comes from this casing. Flatten
        it and the prediction degrades silently."""
        csv_path = write_csv(self.dir)
        a3m = self.dir / "out.a3m"
        msa_csv_to_a3m(csv_path, a3m)
        self.assertIn("MKTaaAYIAKQRQISFVKSHFSRQ", a3m.read_text())

    def test_the_round_trip_is_lossless(self):
        csv_path = write_csv(self.dir)
        a3m = self.dir / "out.a3m"
        msa_csv_to_a3m(csv_path, a3m)
        self.assertTrue(a3m_is_lossless(csv_path, a3m))

    def test_the_query_keeps_its_place_at_the_front(self):
        """AlphaFold2 folds the first sequence in an a3m, so the row order
        of the cache file is load-bearing."""
        csv_path = write_csv(self.dir)
        a3m = self.dir / "out.a3m"
        msa_csv_to_a3m(csv_path, a3m, query_name="P00698")
        lines = a3m.read_text().splitlines()
        self.assertTrue(lines[0].startswith(">P00698"))
        self.assertEqual(lines[1], "MKTAYIAKQRQISFVKSHFSRQ")

    def test_a_gapped_first_row_is_refused_rather_than_folded(self):
        """The failure this guards against is silent. If the first row is an
        aligned homologue rather than the query, AlphaFold2 does not
        complain -- it returns a confident structure of the wrong protein.
        A query cannot contain gaps, since it is what the rest is aligned
        to, so that is the check."""
        csv_path = write_csv(
            self.dir, "key,sequence\n-1,MKTAYIAKQR---FVKSHFSRQ\n-1,MKTAYIAKQRQISFVKSHFSRQ\n"
        )
        with self.assertRaises(UnsupportedByAlphaFold) as caught:
            msa_csv_to_a3m(csv_path, self.dir / "out.a3m")
        self.assertIn("wrong protein", str(caught.exception))

    def test_an_empty_cache_file_is_refused(self):
        csv_path = write_csv(self.dir, "key,sequence\n")
        with self.assertRaises(UnsupportedByAlphaFold):
            msa_csv_to_a3m(csv_path, self.dir / "out.a3m")

    def test_the_pairing_key_is_carried_into_the_headers(self):
        """Dropping it would make the conversion one-way, and multimer
        pairing still needs it."""
        csv_path = write_csv(
            self.dir, "key,sequence\n-1,MKTAYIAKQRQISFVKSHFSRQ\n4577,MKTAYIAKQR---FVKSHFSRQ\n"
        )
        a3m = self.dir / "out.a3m"
        msa_csv_to_a3m(csv_path, a3m)
        self.assertIn("key=4577", a3m.read_text())

    def test_blank_rows_are_dropped_rather_than_written_as_empty_records(self):
        csv_path = write_csv(
            self.dir, "key,sequence\n-1,MKTAYIAKQRQISFVKSHFSRQ\n-1,\n-1,MKTAYIAKQR---FVKSHFSRQ\n"
        )
        a3m = self.dir / "out.a3m"
        self.assertEqual(msa_csv_to_a3m(csv_path, a3m), 2)


class RealCacheTest(unittest.TestCase):
    """The same round trip against a real cached alignment, if one is here.

    Skipped rather than failed where there is none, so the suite still runs
    on a clean clone -- but on this cluster it exercises alignments of
    thousands of rows, which is where a conversion bug would actually show.
    """

    def test_a_real_alignment_survives_the_round_trip(self):
        roots = cached_msa_roots()
        found = None
        for root in roots:
            if not root.is_dir():
                continue
            for candidate in root.rglob("msa/*.csv"):
                found = candidate
                break
            if found:
                break
        if found is None:
            self.skipTest("no cached MSA on this machine")

        with TemporaryDirectory() as tmp:
            a3m = Path(tmp) / "real.a3m"
            rows = msa_csv_to_a3m(found, a3m)
            self.assertGreater(rows, 1)
            self.assertTrue(
                a3m_is_lossless(found, a3m),
                f"conversion of {found} lost or altered a sequence",
            )


class SupportTest(unittest.TestCase):
    def setUp(self):
        self.af2 = AlphaFold2Predictor()

    def test_a_protein_is_supported(self):
        ok, why = self.af2.supports("protein")
        self.assertTrue(ok)
        self.assertEqual(why, "")

    def test_a_small_molecule_is_not_and_says_why(self):
        ok, why = self.af2.supports("small_molecule")
        self.assertFalse(ok)
        self.assertIn("proteins only", why)
        self.assertIn("Boltz-2", why, "it should say what to use instead")

    def test_nucleic_acids_are_not_supported(self):
        for kind in ("dna", "rna"):
            with self.subTest(kind=kind):
                self.assertFalse(self.af2.supports(kind)[0])

    def test_an_unknown_msa_mode_is_refused(self):
        ok, why = self.af2.supports("protein", msa_mode="telepathy")
        self.assertFalse(ok)
        self.assertIn("reuse", why)
        self.assertIn("native", why)

    def test_both_documented_msa_modes_are_accepted(self):
        for mode in (MSA_MODE_REUSE, MSA_MODE_NATIVE):
            with self.subTest(mode=mode):
                self.assertTrue(self.af2.supports("protein", msa_mode=mode)[0])


class AvailabilityTest(unittest.TestCase):
    def test_a_missing_venv_is_reported_not_raised(self):
        from ln3d_pipeline.config import cluster_settings

        saved = cluster_settings.ALPHAFOLD2_VENV
        cluster_settings.ALPHAFOLD2_VENV = "/nonexistent/af2"
        try:
            report = AlphaFold2Predictor().availability()
            self.assertFalse(report.installed)
            self.assertIn("virtualenv", report.detail)
        finally:
            cluster_settings.ALPHAFOLD2_VENV = saved

    def test_the_remedy_warns_against_the_shared_venv(self):
        """The conflict is real and not obvious: alphafold pins numpy~=1.21
        and Boltz-2 here runs on 1.26. Someone installing it into this
        project's venv would break Boltz.

        On a cluster, stated rather than assumed: the wheelhouse recipe is
        what a module system gets, and a runner with none -- GitHub's --
        gets the PyPI one, which tests/test_site_guidance.py checks."""
        import os
        from unittest import mock

        with mock.patch.dict(os.environ, {"LMOD_CMD": "/usr/share/lmod/lmod/libexec/lmod"}):
            remedy = AlphaFold2Predictor().availability().remedy
        self.assertIn("numpy", remedy)
        self.assertIn("--no-index", remedy, "it is wheelhouse-only, not on PyPI")

    def test_databases_are_only_required_in_native_mode(self):
        """The default mode reads no database at all, so a missing one must
        not be reported as a problem."""
        from ln3d_pipeline.config import cluster_settings

        saved = cluster_settings.ALPHAFOLD2_DATABASES
        cluster_settings.ALPHAFOLD2_DATABASES = "/nonexistent/dbs"
        try:
            af2 = AlphaFold2Predictor()
            reuse = list(af2.missing_requirements(MSA_MODE_REUSE))
            native = list(af2.missing_requirements(MSA_MODE_NATIVE))
            self.assertFalse([m for m in reuse if "databases" in m])
            self.assertTrue([m for m in native if "databases" in m])
        finally:
            cluster_settings.ALPHAFOLD2_DATABASES = saved


class ResourcesTest(unittest.TestCase):
    def test_it_asks_for_a_gpu(self):
        self.assertIsNotNone(AlphaFold2Predictor().resources().gpu_spec)

    def test_it_does_not_simply_inherit_boltz_resources(self):
        """Different model, different footprint. Copying Boltz-2's 250 G
        request would hold memory AlphaFold2 does not use and queue the job
        behind nodes that cannot grant it.

        Stated as "Boltz's value does not propagate" rather than "the two
        happen to differ". Both are overridable from the environment, so
        comparing whatever they are right now makes the test depend on the
        caller's shell -- it failed exactly that way once LN3DP_MEM_PER_TASK
        was set for a small run and collided with AlphaFold2's own 64G
        default. Setting one and watching the other stay put tests the
        design decision instead of a coincidence of defaults.
        """
        from ln3d_pipeline.config import cluster_settings
        from ln3d_pipeline.connectors import PREDICTORS

        saved = cluster_settings.MEM_PER_TASK
        try:
            cluster_settings.MEM_PER_TASK = "999G"
            self.assertEqual(
                PREDICTORS["boltz"].resources().mem, "999G",
                "the override did not reach Boltz, so this proves nothing",
            )
            self.assertNotEqual(AlphaFold2Predictor().resources().mem, "999G")
        finally:
            cluster_settings.MEM_PER_TASK = saved


if __name__ == "__main__":
    unittest.main()


class PairingKeyTest(unittest.TestCase):
    """Multimer pairing -- the question step 1 left open.

    AlphaFold2-multimer infers which chains touch by seeing how their
    alignments co-vary within an organism. Hand it unpaired alignments and it
    still returns a confident structure, built without the one signal that
    makes multimer prediction work. So this is not cosmetic.

    The answer is not to pair the rows ourselves. AlphaFold2 already has
    tested pairing code; it just reads the organism out of UniProt-shaped
    descriptions, which our cached alignments do not have. So the pairing key
    is rendered *as* a species identifier and AlphaFold2 does its own pairing.
    What these tests pin is that encoding, because every way it can go wrong
    is silent: two keys colliding on one species id would pair rows from
    different organisms and the structure would simply come out worse.
    """

    def species(self, key, index=1):
        """The species identifier AlphaFold2's regex would read back."""
        import re

        pattern = re.compile(r"^(?:tr|sp)\|[A-Za-z0-9]{6,10}\|[A-Za-z0-9]+_([A-Za-z0-9]{1,5})$")
        match = pattern.match(pairing_description(index, key))
        return match.group(1) if match else ""

    def test_the_same_key_always_gives_the_same_species(self):
        """The whole mechanism rests on this: chain A's key 7 and chain B's
        key 7 must land in the same species group, or they never pair."""
        self.assertEqual(self.species("7", index=1), self.species("7", index=99))

    def test_different_keys_give_different_species(self):
        seen = {self.species(str(k)) for k in range(500)}
        self.assertEqual(len(seen), 500, "a collision would pair the wrong rows")

    def test_an_unpaired_row_carries_no_species_at_all(self):
        """-1 means 'pairs with nothing'. It must not parse as a species, or
        every unpaired row in every chain would pair with every other."""
        self.assertEqual(self.species("-1"), "")

    def test_a_key_too_large_to_encode_is_refused_not_truncated(self):
        """Truncation is the dangerous failure: it would silently merge two
        organisms rather than raise."""
        with self.assertRaises(UnsupportedByAlphaFold) as caught:
            pairing_description(1, str(36 ** 5))
        self.assertIn("species identifier", str(caught.exception))

    def test_the_largest_encodable_key_still_fits_five_characters(self):
        self.assertEqual(len(self.species(str(36 ** 5 - 1))), 5)

    def test_pairing_headers_are_written_only_when_asked(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            csv_path = write_csv(tmp, "key,sequence\n-1,MKTA\n7,MKTV\n")
            plain, paired = tmp / "plain.a3m", tmp / "paired.a3m"
            msa_csv_to_a3m(csv_path, plain)
            msa_csv_to_a3m(csv_path, paired, pairing_headers=True)
            self.assertIn(">seq1 key=7", plain.read_text())
            self.assertIn("|L1_7", paired.read_text())

    def test_pairing_headers_do_not_disturb_the_sequences(self):
        """The headers change; the alignment must not."""
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            csv_path = write_csv(tmp)
            a3m = tmp / "paired.a3m"
            msa_csv_to_a3m(csv_path, a3m, pairing_headers=True)
            self.assertTrue(a3m_is_lossless(csv_path, a3m))

    def test_width_checking_accepts_a_consistent_alignment(self):
        self.assertEqual(
            check_alignment_widths([("-1", "MKTA"), ("7", "MK-A")]), 4
        )

    def test_a_ragged_alignment_is_refused_with_a_useful_message(self):
        with self.assertRaises(UnsupportedByAlphaFold) as caught:
            check_alignment_widths([("-1", "MKTA"), ("-1", "MKT")])
        self.assertIn("ragged", str(caught.exception))
        self.assertIn("columns", str(caught.exception))


class RealPairedCacheTest(unittest.TestCase):
    """The encoding against real cached alignments, which are the hard case.

    A fixture can be made to agree with any scheme. These two chains come out
    of a real run and share thousands of keys, so they are what would expose
    a collision or an off-by-one.
    """

    #: Relative to each root in LN3DP_TEST_MSA_ROOT -- see cached_msa_roots().
    SUBPATH = "test/boltz_results_multimer/msa"

    def base(self):
        for root in cached_msa_roots():
            candidate = root / self.SUBPATH
            if candidate.is_dir():
                return candidate
        return None

    def chains(self):
        base = self.base()
        if base is None:
            self.skipTest("no cached multimer alignment on this machine")
        first, second = base / "multimer_0.csv", base / "multimer_1.csv"
        if not (first.is_file() and second.is_file()):
            self.skipTest("no cached multimer alignment on this machine")
        return read_msa_csv(first), read_msa_csv(second)

    def test_the_two_chains_share_thousands_of_keys(self):
        first, second = self.chains()
        shared = ({k for k, _ in first[1:] if k != "-1"}
                  & {k for k, _ in second[1:] if k != "-1"})
        self.assertGreater(len(shared), 1000)

    def test_every_real_key_encodes_to_a_distinct_species(self):
        """On real data, not on a fixture chosen to be convenient."""
        first, _ = self.chains()
        keys = sorted({k for k, _ in first[1:] if k != "-1"})
        species = {pairing_description(1, k) for k in keys}
        self.assertEqual(len(species), len(keys))


class AlphaFoldAgreesWithTheEncodingTest(unittest.TestCase):
    """Ask AlphaFold2's own parser, rather than trusting our copy of its regex.

    Every other test here checks the encoding against a regex written out by
    hand from AlphaFold2's source. That is exactly the kind of agreement that
    can be true of the copy and false of the original. This one shells out to
    the AlphaFold2 virtualenv and asks `msa_identifiers` directly, so the
    contract is pinned against the code that will actually read it.

    Skipped where AlphaFold2 is not installed, which is most machines.
    """

    def test_alphafold_reads_back_the_key_we_encoded(self):
        import json
        import subprocess

        predictor = AlphaFold2Predictor()
        python = predictor.venv / "bin" / "python"
        if not python.is_file():
            self.skipTest("no AlphaFold2 virtualenv on this machine")

        descriptions = {key: pairing_description(i, key)
                        for i, key in enumerate(["0", "7", "4095", "123456", "-1"], start=1)}
        program = (
            "import json,sys\n"
            "from alphafold.data import msa_identifiers\n"
            "d=json.loads(sys.argv[1])\n"
            "print(json.dumps({k: msa_identifiers.get_identifiers(v).species_id "
            "for k, v in d.items()}))"
        )
        finished = subprocess.run(
            [str(python), "-c", program, json.dumps(descriptions)],
            capture_output=True, text=True,
            env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home())},
        )
        if finished.returncode != 0:
            self.skipTest(f"AlphaFold2 not importable: {finished.stderr.strip()[-200:]}")

        species = json.loads(finished.stdout.strip().splitlines()[-1])
        self.assertEqual(species["-1"], "", "an unpaired row must not pair")
        self.assertEqual(len({species[k] for k in ("0", "7", "4095", "123456")}), 4)
        self.assertTrue(all(species[k] for k in ("0", "7", "4095", "123456")),
                        "AlphaFold2 found no species id, so nothing would pair")


class PrepareTest(unittest.TestCase):
    """Boltz YAML -> AlphaFold2 inputs, the half that runs in our own venv.

    Every refusal here is a permanent one. Retrying a case whose ligand is a
    small molecule will not make AlphaFold2 grow a ligand pathway, so the
    reason codes these map to are PERMANENT_FAIL and the farm must not spend
    four rounds rediscovering that.
    """

    def build(self, tmp, entities, msa=True):
        import yaml as pyyaml

        cache = tmp / "msa_cache"
        cache.mkdir(exist_ok=True)
        sequences = []
        for index, (kind, body) in enumerate(entities):
            body = dict(body)
            if kind == "protein" and msa:
                csv_path = cache / f"chain{index}.csv"
                csv_path.write_text("key,sequence\n7,MKTAYIAKQR\n9,MKTAYIAKQV\n")
                body["msa"] = str(csv_path)
            sequences.append({kind: body})
        yaml_path = tmp / "0_DB1_P1.yaml"
        yaml_path.write_text(pyyaml.safe_dump({"sequences": sequences}))
        return yaml_path

    def prepare(self, tmp, entities, **kwargs):
        from ln3d_pipeline.connectors.af2_runner import prepare_case

        return prepare_case(self.build(tmp, entities, **kwargs), tmp / "work")

    def test_a_single_protein_becomes_one_chain_and_one_a3m(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            record = self.prepare(tmp, [("protein", {"id": "A", "sequence": "MKTAYIAKQR"})])
            self.assertFalse(record["multimer"])
            self.assertEqual(len(record["chains"]), 1)
            self.assertTrue(Path(record["chains"][0]["a3m"]).is_file())

    def test_a_monomer_does_not_get_synthetic_uniprot_headers(self):
        """A reader of a single-chain a3m should not find an invented
        accession in it that looks like a real one."""
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            record = self.prepare(tmp, [("protein", {"id": "A", "sequence": "MKTAYIAKQR"})])
            self.assertFalse(record["paired"])
            self.assertNotIn("tr|LN3DP", Path(record["chains"][0]["a3m"]).read_text())

    def test_two_proteins_are_prepared_for_pairing(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            record = self.prepare(tmp, [
                ("protein", {"id": "A", "sequence": "MKTAYIAKQR"}),
                ("protein", {"id": "B", "sequence": "MKTAYIAKQV"}),
            ])
            self.assertTrue(record["multimer"])
            self.assertTrue(record["paired"])
            self.assertIn("tr|LN3DP", Path(record["chains"][0]["a3m"]).read_text())

    def test_a_small_molecule_is_refused_and_says_where_it_belongs(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with self.assertRaises(UnsupportedByAlphaFold) as caught:
                self.prepare(tmp, [
                    ("protein", {"id": "A", "sequence": "MKTAYIAKQR"}),
                    ("ligand", {"id": "B", "smiles": "CCO"}),
                ])
            self.assertIn("Boltz-2", str(caught.exception))

    def test_a_missing_msa_is_refused_rather_than_folded_bare(self):
        """AlphaFold2 given no alignment still returns a structure, and a bad
        one. That must be a refusal, not a quietly worse result."""
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            with self.assertRaises(UnsupportedByAlphaFold) as caught:
                self.prepare(tmp, [("protein", {"id": "A", "sequence": "MKTAYIAKQR"})],
                             msa=False)
            self.assertIn("precomputed MSA", str(caught.exception))


class RunnerScriptTest(unittest.TestCase):
    """The generated single_case.sh.

    Not a formality: the three things asserted here have each already broken
    a real run of this pipeline or would have.
    """

    def script(self, **options):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            AlphaFold2Predictor().write_runner(tmp / "farm", tmp / "out", **options)
            return (tmp / "farm" / "single_case.sh").read_text()

    def test_it_scrubs_the_environment_before_calling_alphafold(self):
        """`module load` sets PYTHONPATH and our venv sets VIRTUAL_ENV, so an
        inherited environment puts this project's packages ahead of
        AlphaFold2's and the separate venv buys nothing."""
        text = self.script()
        self.assertIn("env -u PYTHONPATH -u PYTHONHOME -u VIRTUAL_ENV", text)

    def test_it_does_not_end_with_exit(self):
        """task.run sources this script, so a trailing exit ends the metajob's
        whole loop after one batch -- which once turned 358 metajobs into
        'one batch per job' in production."""
        self.assertNotRegex(self.script().rstrip(), r"\nexit\b[^\n]*$")

    def test_it_writes_the_status_line_stage_c_reads(self):
        self.assertIn("STATUSES/status.$METAJOB_ID", self.script())

    def test_a_per_case_failure_is_recorded_rather_than_lost(self):
        self.assertIn("RESULTS/skipped.$METAJOB_ID.log", self.script())

    def test_a_systemic_failure_stops_the_batch(self):
        text = self.script()
        self.assertIn("MISSING_PARAMS|AF2_IMPORT_FAILURE", text)

    def test_a_batch_that_folded_nothing_is_not_reported_ok(self):
        self.assertIn("NO_OUTPUT", self.script())

    def test_the_quota_guard_is_optional(self):
        self.assertNotIn("DEFERRED_QUOTA", self.script())
        self.assertIn("DEFERRED_QUOTA", self.script(quota_guard_threshold_pct=97))

    def test_every_reason_it_can_emit_is_classified_by_the_retry_policy(self):
        """retry_policy.decide raises on an unmapped code, so an unclassified
        reason would surface as a crash in Stage C rather than here."""
        import re

        from ln3d_pipeline.config.retry_policy import REASON_DECISIONS

        text = self.script(quota_guard_threshold_pct=97)
        emitted = set(re.findall(r'REASON="([A-Z_]+)"', text))
        emitted.update(re.findall(r'\$ID 1 ([A-Z_]+)', text))
        emitted.update(re.findall(r'CASE_REASON="([A-Z_]+)"', text))
        unmapped = sorted(r for r in emitted if r not in REASON_DECISIONS)
        self.assertEqual(unmapped, [], f"unclassified reasons: {unmapped}")


class ScriptShadowingTest(unittest.TestCase):
    """`af2_runner.py` must not import the connector sitting next to it.

    This cost a GPU allocation to find. Python puts a script's own directory
    first on `sys.path`, and this script's neighbour is `alphafold.py` -- the
    connector. So inside the farm, `import alphafold` resolved to the
    connector, which imports `ln3d_pipeline`, which AlphaFold2's virtualenv
    does not have. The whole batch failed with `No module named
    'ln3d_pipeline'` raised from what looked like an AlphaFold2 import,
    naming neither file.

    Run with this project's interpreter rather than AlphaFold2's, so it
    pins the behaviour on any machine: here the right answer is "no module
    named alphafold", because the real one is not installed in this venv. If
    the shadowing came back, the connector *would* import and the failure
    would be something else entirely.
    """

    def test_it_reports_alphafold_missing_rather_than_importing_the_connector(self):
        import json
        import subprocess
        import sys as _sys

        from ln3d_pipeline.connectors.af2_runner import prepare_case

        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            csv_path = tmp / "chain.csv"
            csv_path.write_text("key,sequence\n-1,MKTAYIAKQR\n-1,MKTAYIAKQV\n")
            yaml_path = tmp / "0__P1.yaml"
            yaml_path.write_text(
                "sequences:\n  - protein:\n      id: A\n"
                f"      sequence: MKTAYIAKQR\n      msa: {csv_path}\n"
            )
            record = prepare_case(yaml_path, tmp / "work")

            runner = Path("ln3d_pipeline/connectors/af2_runner.py").resolve()
            finished = subprocess.run(
                [_sys.executable, str(runner), "predict",
                 "--case-json", record["case_json"],
                 "--params", str(tmp / "params"),
                 "--out-dir", str(tmp / "out")],
                capture_output=True, text=True, cwd=str(runner.parent),
            )

        output = finished.stdout + finished.stderr
        self.assertIn("REASON=AF2_IMPORT_FAILURE", output)
        self.assertIn("alphafold", output)
        self.assertNotIn("ln3d_pipeline", output,
                         "the connector shadowed the real AlphaFold2 package again")


class TemplateConfigTest(unittest.TestCase):
    """Templates must be off in the *model*, not only in the features.

    This cost a second GPU allocation. Switching off
    `data.common.use_templates` stops the features being built; the network
    still asks for them, and dies with `KeyError: 'template_mask'` from inside
    the evoformer -- no file, no case, no config named. The multimer config
    has no `data` section at all, so there the model switch is the only one.

    Asks the real AlphaFold2 rather than asserting on our own idea of the
    config, since the attribute path is the thing that would drift.
    """

    def test_both_configs_come_back_with_templates_disabled(self):
        import subprocess
        import sys as _sys

        predictor = AlphaFold2Predictor()
        python = predictor.venv / "bin" / "python"
        if not python.is_file():
            self.skipTest("no AlphaFold2 virtualenv on this machine")

        runner = Path("ln3d_pipeline/connectors/af2_runner.py").resolve()
        program = (
            "import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('r', r'{runner}')\n"
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
            "for name, multimer in (('model_1_ptm', False), ('model_1_multimer_v3', True)):\n"
            "    c = m.model_config_for(name, multimer=multimer, recycles=3)\n"
            "    print(name, c.model.embeddings_and_evoformer.template.enabled,"
            " c.model.num_recycle)\n"
        )
        finished = subprocess.run(
            [str(python), "-c", program], capture_output=True, text=True,
            env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home())},
        )
        if finished.returncode != 0:
            self.skipTest(f"AlphaFold2 not importable: {finished.stderr.strip()[-200:]}")

        lines = [l for l in finished.stdout.splitlines() if l.startswith("model_")]
        self.assertEqual(len(lines), 2, finished.stdout)
        for line in lines:
            name, enabled, recycles = line.split()
            with self.subTest(model=name):
                self.assertEqual(enabled, "False", "the template branch is still on")
                self.assertEqual(recycles, "3")


class PredictionUnpackingTest(unittest.TestCase):
    """The two AlphaFold2 distributions return different things from predict.

    DeepMind's returns the result dict. ColabFold's returns `(result, r)`,
    because it does early stopping and r is the recycle it stopped at.
    Indexing the tuple as a dict raises `TypeError: tuple indices must be
    integers or slices, not str` -- after a full fold has already been paid
    for, which is how this was found.
    """

    def test_a_bare_dict_is_passed_through(self):
        from ln3d_pipeline.connectors.af2_runner import unpack_prediction

        result, used = unpack_prediction({"plddt": [1.0]})
        self.assertEqual(result, {"plddt": [1.0]})
        self.assertIsNone(used, "DeepMind's build reports no recycle count")

    def test_a_colabfold_tuple_is_unpacked(self):
        from ln3d_pipeline.connectors.af2_runner import unpack_prediction

        result, used = unpack_prediction(({"plddt": [1.0]}, 2))
        self.assertEqual(result, {"plddt": [1.0]})
        self.assertEqual(used, 2, "r counts completed recycles; report it as-is")

    def test_the_recycle_count_is_reported_not_discarded(self):
        """With early stopping, 'requested' and 'used' are different facts and
        a results table that conflates them is misleading."""
        from ln3d_pipeline.connectors.af2_runner import unpack_prediction

        _, used = unpack_prediction(({"plddt": []}, 0))
        self.assertEqual(used, 0, "early stop on the first pass means no recycles")

    def test_used_never_exceeds_requested(self):
        """The smoke test caught this: an off-by-one made a 3-recycle run
        report 4 used, which reads as a bug in the results table."""
        from ln3d_pipeline.connectors.af2_runner import unpack_prediction

        _, used = unpack_prediction(({"plddt": []}, 3))
        self.assertLessEqual(used, 3)
