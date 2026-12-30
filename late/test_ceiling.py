import unittest
from itertools import combinations

import numpy as np
from scipy.stats import hypergeom

from ceiling import bounds, summarize


class CeilingTest(unittest.TestCase):
    def test_zero_observations(self):
        for estimate in bounds(7, 3, [0, 1, 2], batch=7):
            np.testing.assert_allclose(estimate, 0.07)

    def test_tiny_nested(self):
        # Exhaust all deterministic sequential count-threshold rules on a small grid.
        size, target, risk = 6, 3, 0.25
        simple, dp = bounds(size, target, [0, 1, 2], 2, risk)
        self.assertTrue(np.any(dp < simple - 1e-6))
        for a in range(-1, 3):
            for b in range(-1, 5):

                def saved(k):
                    return [
                        4
                        if sum(i < 2 for i in pos) <= a
                        else 2
                        if sum(i < 4 for i in pos) <= b
                        else 0
                        for pos in combinations(range(size), k)
                    ]

                if np.mean(np.array(saved(target)) > 0) <= risk:
                    for k in range(target):
                        self.assertLessEqual(np.mean(saved(k)), dp[k] + 1e-10)

    def test_one_look_and_hit_credit(self):
        x = summarize([0, 2, 3, 4], 3, 4, 0, 6, 2, 0.1)
        self.assertAlmostEqual(x["fitted_expected_images_saved_on_failures"], 2 * (1 + 1 / 15))
        self.assertLessEqual(
            x["fitted_expected_images_saved_through_first_hits"], x["dp_upper_images"]
        )
        y = summarize([3, 4], 3, 2, 0, 6, 2, 0.2)
        self.assertAlmostEqual(y["dp_upper_pct"], 20)
        self.assertAlmostEqual(
            y["fitted_expected_images_saved_through_first_hits"],
            4 * sum(hypergeom.cdf(0, 6, k, 2) for k in (3, 4)),
        )

    def test_invalid(self):
        with self.assertRaises(ValueError):
            bounds(8, 3, [3], 2)
        with self.assertRaises(ValueError):
            summarize([0], 3, 2, 0, 6, 2, 0.01)
