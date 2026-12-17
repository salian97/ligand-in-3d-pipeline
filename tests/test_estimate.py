"""
`ln3dp-estimate`'s calibration half.

The behaviour worth protecting is the sampling: on a skewed distribution a
random sample gives a confidently wrong mean, and that wrongness is
invisible in the number it produces.
"""

import statistics
import unittest

from ln3d_pipeline import estimate as E


#: A realistically skewed population: many small targets, a long tail of
#: large ones. The tail is where the cost is.
SKEWED = [80] * 60 + [150] * 25 + [400] * 10 + [1800] * 5


class BandingTest(unittest.TestCase):
    def test_bands_hold_equal_counts_not_equal_widths(self):
        """Equal width would put almost everything in the first band of a
        skewed distribution and leave the rest nearly empty.

        Checked on a smooth population, because that is where balance is
        actually achievable: a population with only four distinct lengths
        cannot be split evenly, and demanding it would force the bands to
        stop tracking real lengths.
        """
        smooth = list(range(50, 1050, 10))
        bands = E.length_bands(smooth, n_bands=4)
        counts = [b.population for b in bands]
        self.assertEqual(sum(counts), len(smooth))
        self.assertEqual(len(set(counts)), 1, f"uneven bands: {counts}")

    def test_every_row_is_accounted_for(self):
        bands = E.length_bands(SKEWED, n_bands=4)
        self.assertEqual(sum(b.population for b in bands), len(SKEWED))

    def test_a_dominant_length_does_not_swallow_the_tail(self):
        """60 of 100 rows share one length. Quantile cuts all land inside
        that block, so without care the expensive 1800-residue tail shares
        a band with 150s and its cost is averaged away -- the exact error
        banding exists to prevent.
        """
        bands = E.length_bands(SKEWED, n_bands=4)
        tail = bands[-1]
        self.assertEqual(tail.low, 1800)
        self.assertEqual(tail.population, 5)

    def test_a_population_of_one_length_yields_one_band(self):
        bands = E.length_bands([300] * 40, n_bands=4)
        self.assertEqual(len(bands), 1)
        self.assertEqual(bands[0].population, 40)

    def test_the_long_tail_gets_its_own_band(self):
        bands = E.length_bands(SKEWED, n_bands=4)
        self.assertEqual(bands[-1].high, 1800)
        self.assertLess(bands[0].high, 1800)

    def test_a_length_lands_in_the_right_band(self):
        bands = E.length_bands(SKEWED, n_bands=4)
        self.assertEqual(E.band_for(80, bands).index, 0)
        self.assertEqual(E.band_for(1800, bands).index, bands[-1].index)

    def test_a_length_beyond_the_population_is_clamped_not_dropped(self):
        """An estimate must account for every row, including one longer
        than anything the bands were built from."""
        bands = E.length_bands(SKEWED, n_bands=4)
        self.assertIsNotNone(E.band_for(9999, bands))
        self.assertIsNotNone(E.band_for(1, bands))

    def test_an_empty_population_is_refused(self):
        with self.assertRaises(E.EstimateError):
            E.length_bands([])


class SamplingTest(unittest.TestCase):
    def setUp(self):
        self.rows = [{"i": i} for i in range(len(SKEWED))]

    def test_every_band_is_represented(self):
        """The whole point. A random sample of this population would usually
        miss the 1800-residue tail entirely and under-project the total."""
        chosen = E.stratified_sample(self.rows, SKEWED, size=12, n_bands=4)
        bands = E.length_bands(SKEWED, n_bands=4)
        self.assertEqual(set(chosen), {b.index for b in bands})
        for positions in chosen.values():
            self.assertTrue(positions)

    def test_the_sample_is_deterministic(self):
        """An estimate that changes between runs cannot defend a decision,
        and two people sizing the same dataset must get the same number."""
        first = E.stratified_sample(self.rows, SKEWED, size=12)
        second = E.stratified_sample(self.rows, SKEWED, size=12)
        self.assertEqual(first, second)

    def test_mismatched_lengths_are_refused_rather_than_zipped(self):
        """Silently truncating would estimate a different dataset than the
        one asked about."""
        with self.assertRaises(E.EstimateError):
            E.stratified_sample(self.rows, SKEWED[:10])

    def test_a_tiny_request_still_covers_every_band(self):
        chosen = E.stratified_sample(self.rows, SKEWED, size=1, n_bands=4)
        self.assertEqual(len(chosen), 4)


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        self.bands = E.length_bands(SKEWED, n_bands=4)

    def test_each_band_scales_by_its_own_population(self):
        """Not by the overall mean -- that is the error stratifying exists
        to prevent."""
        costs = {b.index: [1.0] for b in self.bands}
        costs[self.bands[-1].index] = [100.0]
        projection = E.project(costs, self.bands, "GPU time", "minutes")

        naive = statistics.fmean([1.0, 1.0, 1.0, 100.0]) * len(SKEWED)
        self.assertNotAlmostEqual(projection.best, naive, delta=1.0)
        expected = sum(
            (100.0 if b.index == self.bands[-1].index else 1.0) * b.population
            for b in self.bands
        )
        self.assertAlmostEqual(projection.best, expected)

    def test_the_spread_comes_from_observed_variation(self):
        costs = {b.index: [1.0, 3.0] for b in self.bands}
        projection = E.project(costs, self.bands, "GPU time", "minutes")
        self.assertLess(projection.low, projection.best)
        self.assertGreater(projection.high, projection.best)

    def test_a_wide_spread_is_detectable(self):
        """So the report can say the range is wide rather than printing a
        number that looks precise."""
        costs = {b.index: [1.0, 50.0] for b in self.bands}
        projection = E.project(costs, self.bands, "GPU time", "minutes")
        self.assertGreater(projection.spread_ratio, 10)

    def test_a_narrow_spread_is_not_flagged(self):
        """Or the warning means nothing."""
        costs = {b.index: [10.0, 11.0] for b in self.bands}
        projection = E.project(costs, self.bands, "GPU time", "minutes")
        self.assertLess(projection.spread_ratio, 2)

    def test_the_metric_is_not_capped_by_the_mean(self):
        """high/best cannot exceed 2 for a two-point sample whatever the
        data, so it cannot report the variation it exists to report."""
        costs = {b.index: [1.0, 1000.0] for b in self.bands}
        projection = E.project(costs, self.bands, "GPU time", "minutes")
        self.assertGreater(projection.spread_ratio, 100)

    def test_projecting_with_no_measurements_is_refused(self):
        with self.assertRaises(E.EstimateError):
            E.project({}, self.bands, "GPU time", "minutes")


class QuotaTest(unittest.TestCase):
    def test_a_run_that_fits_reports_nothing(self):
        self.assertIsNone(E.quota_exhausted_at(1000, 4, limit=1_000_000))

    def test_a_run_that_does_not_fit_names_the_case_number(self):
        """'This fails at case 250,000 of 400,000' is solved by splitting
        the run; 'this fails' is not actionable at all."""
        at = E.quota_exhausted_at(400_000, 4, limit=1_000_000)
        self.assertEqual(at, 250_000)

    def test_existing_usage_is_counted(self):
        at = E.quota_exhausted_at(400_000, 4, limit=1_000_000,
                                  already_used=900_000)
        self.assertEqual(at, 25_000)

    def test_a_filesystem_already_at_quota_reports_zero(self):
        self.assertEqual(
            E.quota_exhausted_at(100, 4, limit=1000, already_used=1000), 0
        )

    def test_aggregation_changes_the_arithmetic(self):
        """Phase 20's whole purpose: peak usage proportional to concurrency
        rather than to dataset size."""
        loose = E.inodes_per_case("boltz", aggregated=False)
        packed = E.inodes_per_case("boltz", aggregated=True)
        self.assertLess(packed, loose)
        self.assertIsNone(
            E.quota_exhausted_at(400_000, packed, limit=1_000_000)
        )
        self.assertIsNotNone(
            E.quota_exhausted_at(400_000, loose, limit=1_000_000)
        )

    def test_docking_costs_more_files_than_folding(self):
        """A HADDOCK3 run writes a directory of numbered module steps, not
        one structure."""
        self.assertGreater(E.inodes_per_case("haddock3"),
                           E.inodes_per_case("boltz"))


class RenderTest(unittest.TestCase):
    def test_a_quota_warning_names_the_case_and_the_remedy(self):
        bands = E.length_bands(SKEWED, n_bands=4)
        text = "\n".join(E.render(bands, [], cases=400_000,
                                  exhausted_at=250_000, quota_limit=1_000_000))
        self.assertIn("250,000", text)
        self.assertIn("aggregation", text)

    def test_a_run_that_fits_says_so(self):
        """Silence here used to look identical to a check that never ran."""
        bands = E.length_bands(SKEWED, n_bands=4)
        text = "\n".join(E.render(bands, [], cases=1000, quota_limit=1_000_000,
                                  quota_used=100, files_needed=4000))
        self.assertIn("fits", text)
        self.assertIn("4,000", text)
        self.assertIn("999,900", text)

    def test_an_unread_limit_is_reported_not_omitted(self):
        bands = E.length_bands(SKEWED, n_bands=4)
        text = "\n".join(E.render(bands, [], cases=1000))
        self.assertIn("could not read", text)
        self.assertNotIn("fits", text)


class FilesystemLimitTest(unittest.TestCase):
    def test_a_path_not_made_yet_is_answered_for_its_parent(self):
        """A new machine's runs directory does not exist until the first
        run makes it, and `df` fails on a missing path."""
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "ln3dp-runs" / "not-yet"
            self.assertEqual(E.filesystem_inode_limit(missing),
                             E.filesystem_inode_limit(tmp))

    def test_bands_are_shown_with_their_share(self):
        bands = E.length_bands(SKEWED, n_bands=4)
        text = "\n".join(E.render(bands, [], cases=len(SKEWED)))
        self.assertIn("residues", text)
        self.assertIn("%", text)


if __name__ == "__main__":
    unittest.main()
