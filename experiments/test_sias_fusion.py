"""Small independent controls for the archived-map attribution."""

import unittest

import numpy as np

from experiments.sias_fusion import FPRS, above, channel_auc, decompose, thresholds


class FusionTests(unittest.TestCase):
    def test_thresholds_with_ties_and_unequal_image_sizes(self):
        rng = np.random.default_rng(42)
        parts = [np.sort(rng.integers(0, 100, n)) for n in (401, 760, 1200)]
        full = np.concatenate(parts)
        actual = thresholds(parts[:1], parts[1:])
        counts = np.array([np.count_nonzero(full > t) for t in actual])
        np.testing.assert_array_equal(sum(above(x, actual) for x in parts), counts)
        self.assertTrue(np.all(counts <= np.floor(full.size * FPRS)))
        self.assertTrue(all((full >= t).sum() > int(full.size * r) for t, r in zip(actual, FPRS)))

    def test_only_negative_source_moves(self):
        q = np.arange(10)
        for t, expected in [
            ([3, 5, 3, 5], [60, 40, 0, -20, 0, -20]),
            ([3, 3, 5, 5], [60, 40, 0, 0, -20, -20]),
        ]:
            y = channel_auc([q, q], 10, np.array(t)[:, None])
            np.testing.assert_allclose(decompose(y[:, 0]), expected)

    def test_saturation_and_efficiency(self):
        y = channel_auc([np.arange(10), np.arange(10) + 2], 5, np.array([6, 7, 8, 10])[:, None])
        v = decompose(y[:, 0])
        np.testing.assert_allclose(v, [60, 20, 40, -30, -50, -40])
        self.assertAlmostEqual(v[2:5].sum(), v[-1])


if __name__ == "__main__":
    unittest.main()
