"""
Where alignments come from, and what happens when the local search is not there.

The behaviour worth protecting is the fallback policy. A half-configured
MMseqs2 install must never silently become what a run depends on, and an
*explicitly* requested provider must never silently become something else --
those are opposite failures and both are expensive hours into a run.

    python -m unittest tests.test_msa_provider -v
"""

import sys
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from ln3d_pipeline import msa
from ln3d_pipeline.config import cluster_settings as cs
from ln3d_pipeline.framework.msa_handler import msa_key, precomputed_msa_path


@contextmanager
def fake_boltz(compute_msa):
    """Stand in for `boltz.main`, which is not installed everywhere.

    Boltz is not a declared dependency of this project -- it is installed
    separately, from the Alliance wheelhouse on a cluster (see
    docs/environment.md) -- so CI runs these tests on a machine without it.
    Patching the real module would therefore fail to import before it could
    fail a test.

    Planting the module instead works because `ColabFoldProvider` imports
    `compute_msa` lazily *inside* the call, for exactly this reason, and a
    lazy import resolves through `sys.modules`. The provider's own code
    runs unchanged either way.
    """
    main = types.ModuleType("boltz.main")
    main.compute_msa = compute_msa
    package = sys.modules.get("boltz") or types.ModuleType("boltz")
    with mock.patch.dict(sys.modules, {"boltz": package, "boltz.main": main}):
        yield


class SettingsFixture(unittest.TestCase):
    def setUp(self):
        self._saved = {
            name: getattr(cs, name)
            for name in ("MSA_PROVIDER", "MSA_DATABASES", "MSA_MMSEQS2_VENV")
        }
        self._tmp = TemporaryDirectory()
        self.work = Path(self._tmp.name)

    def tearDown(self):
        for name, value in self._saved.items():
            setattr(cs, name, value)
        self._tmp.cleanup()

    def _unavailable_local(self):
        cs.MSA_MMSEQS2_VENV = str(self.work / "nope")
        cs.MSA_DATABASES = str(self.work / "also-nope")


class ResolutionTest(SettingsFixture):
    def test_auto_falls_back_when_the_local_search_is_incomplete(self):
        """A missing database or binary must not strand a run. The web
        service needs nothing installed, so it is always a safe answer."""
        self._unavailable_local()
        cs.MSA_PROVIDER = "auto"
        self.assertEqual(msa.resolve_provider().name, "colabfold")

    def test_an_explicit_unavailable_provider_is_an_error_not_a_fallback(self):
        """The opposite failure, and the more expensive one. Someone asking
        for the local search is trying to avoid 400,000 requests at a free
        shared service; quietly giving them the web service would do exactly
        what they asked not to."""
        self._unavailable_local()
        cs.MSA_PROVIDER = "mmseqs2"
        with self.assertRaises(msa.MsaError) as caught:
            msa.resolve_provider()
        message = str(caught.exception)
        self.assertIn("mmseqs2", message)
        # The remedy, not any one phrase of it: an error that refuses without
        # saying what to install just moves the problem.
        self.assertIn("pip install colabfold", message)
        self.assertIn("LN3DP_MSA_DATABASES", message)
        # And it must name what is actually missing here, not a generic blurb.
        self.assertIn("no sequence databases", message)

    def test_an_unknown_name_is_refused(self):
        cs.MSA_PROVIDER = "hmmer"
        with self.assertRaises(msa.MsaError):
            msa.resolve_provider()

    def test_an_explicit_available_provider_is_honoured(self):
        cs.MSA_PROVIDER = "colabfold"
        self.assertEqual(msa.resolve_provider().name, "colabfold")

    def test_the_default_needs_nothing_installed(self):
        """Ln3DP has to work on a laptop and on clusters with no databases."""
        provider = msa.PROVIDERS[msa.DEFAULT_PROVIDER]()
        self.assertTrue(provider.availability().installed)
        self.assertFalse(provider.needs_databases)

    def test_doctor_sees_every_provider(self):
        self.assertEqual(
            {a.name for a in msa.availability_report()}, set(msa.PROVIDERS)
        )


class DoctorTest(SettingsFixture):
    """What `ln3dp-doctor` says about alignments.

    The report is the thing that stands in for "bundled" in the paper's
    sense, so a provider nobody can see is a provider nobody will configure.
    """

    def _report(self):
        from ln3d_pipeline.doctor import report

        return report()

    def test_every_provider_is_listed_with_what_it_needs(self):
        lines, _ = self._report()
        text = "\n".join(lines)
        for name in msa.PROVIDERS:
            self.assertIn(name, text)
        # Not just the names: what a deployment would have to obtain.
        self.assertIn("578 GB", text)

    def test_the_report_says_which_provider_a_run_would_use(self):
        """Two installed providers and a setting that chooses between them
        is exactly the situation where listing both is not enough."""
        self._unavailable_local()
        cs.MSA_PROVIDER = "auto"
        text = "\n".join(self._report()[0])
        self.assertIn("selected", text)
        self.assertIn("colabfold", text)

    def test_auto_degrading_is_not_reported_as_a_problem(self):
        """Almost no deployment has the local databases -- that is why
        ColabFold is the default, not a fault to report. --strict must not
        fail because an optional provider is absent."""
        self._unavailable_local()
        cs.MSA_PROVIDER = "auto"
        text = "\n".join(self._report()[0])
        self.assertNotIn("FAILED", text)

    def test_a_configured_provider_that_cannot_run_fails_strict(self):
        """The opposite case, and the one worth exiting non-zero for: a run
        configured this way does not degrade, it stops. A job script runs
        `ln3dp-doctor --strict` precisely to find that out first."""
        self._unavailable_local()
        cs.MSA_PROVIDER = "mmseqs2"
        lines, complete = self._report()
        self.assertFalse(complete)
        text = "\n".join(lines)
        self.assertIn("FAILED", text)
        # And the remedy, so the report is actionable rather than just bad news.
        self.assertIn("pip install colabfold", text)


class PairingContractTest(unittest.TestCase):
    """a3m and csv are both valid Boltz input and are *not* equivalent."""

    def test_only_the_csv_provider_claims_to_pair_chains(self):
        """In the csv form `key` carries a taxonomy id, which is what drives
        multimer pairing; parse_a3m is called with taxonomy=None. Declaring
        it means a caller can refuse to route a complex at the local search
        rather than discovering it in the structures."""
        self.assertTrue(msa.ColabFoldProvider().pairs_chains)
        self.assertFalse(msa.MMseqs2Provider().pairs_chains)
        self.assertEqual(msa.ColabFoldProvider().output_format, msa.FORMAT_CSV)
        self.assertEqual(msa.MMseqs2Provider().output_format, msa.FORMAT_A3M)

    def test_where_each_runs_is_declared(self):
        """Opposite constraints: one needs internet so it belongs on a login
        node, the other needs cores so it must not be there."""
        self.assertTrue(msa.ColabFoldProvider().needs_internet)
        self.assertFalse(msa.MMseqs2Provider().needs_internet)
        self.assertTrue(msa.MMseqs2Provider().needs_databases)

    def test_placement_is_declared_not_guessed(self):
        """`bin/submit_pipeline.sh` asks this one question to decide whether
        to run the stage inline or submit it as a job. A provider that
        forgot to answer would get a 578 GB index search on a login node,
        which is the thing the Alliance most asks people not to do."""
        self.assertFalse(msa.ColabFoldProvider().needs_compute_node)
        self.assertTrue(msa.MMseqs2Provider().needs_compute_node)


class CachePathTest(unittest.TestCase):
    """precomputed_msa_path is the single lookup every consumer goes through."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.cache = Path(self._tmp.name)
        self.sequence = "MKVLWAALLVTFLAGCAKA"
        self.key = msa_key(self.sequence)

    def tearDown(self):
        self._tmp.cleanup()

    def test_an_a3m_in_the_cache_is_found(self):
        """Without this a local search would write alignments nothing reads,
        and every case would silently fold with no MSA at all."""
        written = self.cache / f"{self.key}.a3m"
        written.write_text(">q\nSEQ\n")
        self.assertEqual(precomputed_msa_path(self.cache, self.sequence), str(written))

    def test_a_csv_still_wins_when_both_exist(self):
        """Existing caches are csv, and csv carries taxonomy. Preferring it
        keeps multimer pairing working where both are present."""
        (self.cache / f"{self.key}.a3m").write_text(">q\nSEQ\n")
        csv_path = self.cache / f"{self.key}.csv"
        csv_path.write_text("key,sequence\n101,SEQ\n")
        self.assertEqual(precomputed_msa_path(self.cache, self.sequence), str(csv_path))

    def test_an_empty_cache_still_returns_the_csv_path(self):
        """Callers test os.path.isfile on the result, so the miss case has
        to behave exactly as it did before a second format existed."""
        self.assertEqual(
            precomputed_msa_path(self.cache, self.sequence),
            str(self.cache / f"{self.key}.csv"),
        )


class ColabFoldScratchTest(SettingsFixture):
    """compute_msa leaves a per-sequence working directory behind.

    It is never removed by Boltz, and the old code cleared it only *before*
    a retry -- so every sequence that succeeded first time leaked about six
    inodes for the life of the run. Measured at ~6 per unique sequence on
    real runs; at 400,000 sequences that is 2.4 million, more than twice the
    whole quota, silently undoing the MSA packing the cache exists for.

    The tests that were supposed to cover this wrote alignment files by hand
    and counted only *.csv, so they could not have seen it. These fake the
    scratch directory the real call produces.
    """

    def _provider_with_fake_server(self, succeed=True):
        provider = msa.ColabFoldProvider(server_url="http://example.invalid", retries=1)

        def fake_compute_msa(data, target_id, msa_dir, **kwargs):
            scratch = Path(msa_dir) / f"{target_id}_unpaired_tmp_env"
            scratch.mkdir(parents=True, exist_ok=True)
            for name in ("uniref.a3m", "pdb70.m8", "out.tar.gz", "msa.sh"):
                (scratch / name).write_text("x")
            if succeed:
                (Path(msa_dir) / f"{target_id}.csv").write_text("key,sequence\n101,SEQ\n")
            else:
                raise RuntimeError("server said no")

        return provider, fake_compute_msa

    def _run(self, provider, fake, cache):
        with fake_boltz(fake):
            return provider.compute({"k1": "MKV"}, cache, workers=1)

    def test_the_scratch_directory_is_gone_after_success(self):
        cache = self.work / "cache"
        provider, fake = self._provider_with_fake_server(succeed=True)
        result = self._run(provider, fake, cache)

        self.assertEqual(set(result.produced), {"k1"})
        leftovers = [p for p in cache.iterdir() if "tmp" in p.name]
        self.assertEqual(leftovers, [], f"scratch left behind: {leftovers}")

    def test_the_scratch_directory_is_gone_after_failure_too(self):
        """A failing sequence leaks just as much as a succeeding one, and
        at scale most of the leak would come from the ones that worked."""
        cache = self.work / "cache"
        provider, fake = self._provider_with_fake_server(succeed=False)
        result = self._run(provider, fake, cache)

        self.assertEqual(set(result.failed), {"k1"})
        leftovers = [p for p in cache.iterdir() if "tmp" in p.name]
        self.assertEqual(leftovers, [], f"scratch left behind: {leftovers}")

    def test_the_alignment_itself_survives(self):
        """The cleanup must not take the thing we came for."""
        cache = self.work / "cache"
        provider, fake = self._provider_with_fake_server(succeed=True)
        self._run(provider, fake, cache)
        self.assertTrue((cache / "k1.csv").is_file())


class PackingCallbackTest(SettingsFixture):
    """Packing happens as results arrive, not in a sweep at the end.

    That is what keeps loose files proportional to concurrency rather than
    to the dataset -- the whole point of Phase 20's MSA container.
    """

    def test_on_complete_fires_per_alignment_on_the_calling_thread(self):
        import threading

        cache = self.work / "cache"
        provider = msa.ColabFoldProvider(retries=1)
        seen, threads = [], set()

        def fake_compute_msa(data, target_id, msa_dir, **kwargs):
            (Path(msa_dir) / f"{target_id}.csv").write_text("key,sequence\n101,SEQ\n")

        def pack(key, path):
            seen.append(key)
            threads.add(threading.current_thread().name)
            path.unlink()          # as the real packer does

        with fake_boltz(fake_compute_msa):
            result = provider.compute(
                {"k1": "A", "k2": "B", "k3": "C"}, cache, workers=3, on_complete=pack
            )

        self.assertEqual(sorted(seen), ["k1", "k2", "k3"])
        self.assertEqual(len(result.produced), 3)
        self.assertEqual(
            threads, {threading.current_thread().name},
            "packing must happen on the calling thread -- a SQLite connection "
            "belongs to the thread that opened it",
        )
        self.assertEqual(list(cache.glob("*.csv")), [], "loose copies not removed")

    def test_a_failed_pack_becomes_that_sequences_failure(self):
        """Not the pass's. An alignment that cannot be stored is one bad
        sequence, and the other few thousand are still good."""
        provider = msa.ColabFoldProvider(retries=1)

        def fake_compute_msa(data, target_id, msa_dir, **kwargs):
            (Path(msa_dir) / f"{target_id}.csv").write_text("key,sequence\n101,SEQ\n")

        def pack(key, path):
            if key == "k2":
                raise OSError("database is locked")

        with fake_boltz(fake_compute_msa):
            result = provider.compute(
                {"k1": "A", "k2": "B"}, self.work / "cache", workers=2, on_complete=pack
            )

        self.assertEqual(set(result.produced), {"k1"})
        self.assertIn("could not store MSA", result.failed["k2"])


class LocalSearchTest(SettingsFixture):
    def test_an_unavailable_search_reports_per_sequence_rather_than_raising(self):
        """A precompute pass over thousands of sequences has to report what
        failed and keep what did not, the same posture the stage already
        takes with its failure log."""
        self._unavailable_local()
        provider = msa.MMseqs2Provider()
        result = provider.compute({"k1": "MKV", "k2": "MKQ"}, self.work / "cache")
        self.assertEqual(len(result.produced), 0)
        self.assertEqual(set(result.failed), {"k1", "k2"})
        self.assertIn("unavailable", result.failed["k1"])

    def test_every_outstanding_sequence_goes_in_one_search(self):
        """The reason compute() takes a mapping. colabfold_search loads a
        578 GB index before it looks at anything, so one call per sequence
        would be slower than the web service it replaces."""
        provider = msa.MMseqs2Provider()
        cache = self.work / "cache"

        def fake_search(venv, arguments, **kwargs):
            work = Path(arguments[3])
            for record in Path(arguments[1]).read_text().split(">")[1:]:
                (work / f"{record.splitlines()[0]}.a3m").write_text(">q\nSEQ\n")
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch.object(provider, "missing_requirements", return_value=[]), \
             mock.patch("ln3d_pipeline.msa.mmseqs2.run_in_venv", side_effect=fake_search) as run:
            result = provider.compute({"k1": "MKV", "k2": "MKQ", "k3": "MKA"}, cache)

        self.assertEqual(run.call_count, 1, "one search, not one per sequence")
        self.assertEqual(set(result.produced), {"k1", "k2", "k3"})
        self.assertTrue((cache / "k1.a3m").is_file())
        self.assertFalse((cache / "_search").exists(), "scratch left behind")

    def test_a_sequence_with_no_hits_fails_alone(self):
        """One sequence returning nothing must not cost the other few
        thousand their alignments."""
        provider = msa.MMseqs2Provider()

        def partial_search(venv, arguments, **kwargs):
            (Path(arguments[3]) / "k1.a3m").write_text(">q\nSEQ\n")
            return mock.Mock(returncode=0, stdout="", stderr="")

        with mock.patch.object(provider, "missing_requirements", return_value=[]), \
             mock.patch("ln3d_pipeline.msa.mmseqs2.run_in_venv", side_effect=partial_search):
            result = provider.compute({"k1": "MKV", "k2": "MKQ"}, self.work / "cache")

        self.assertEqual(set(result.produced), {"k1"})
        self.assertIn("no alignment", result.failed["k2"])

    def test_already_cached_sequences_are_not_searched_again(self):
        provider = msa.MMseqs2Provider()
        cache = self.work / "cache"
        cache.mkdir()
        (cache / "k1.a3m").write_text(">q\nSEQ\n")

        with mock.patch.object(provider, "missing_requirements", return_value=[]), \
             mock.patch("ln3d_pipeline.msa.mmseqs2.run_in_venv") as run:
            result = provider.compute({"k1": "MKV"}, cache)

        run.assert_not_called()
        self.assertEqual(len(result.produced), 0)
        self.assertEqual(len(result.failed), 0)


if __name__ == "__main__":
    unittest.main()
