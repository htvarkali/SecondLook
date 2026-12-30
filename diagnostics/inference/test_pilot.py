"""Synthetic tests of the feasibility-null e-value. No experiment files are read."""
import math
import unittest

import numpy as np

if __package__:
    from .pilot import score, support, terms
else:
    from pilot import score, support, terms


class PilotTest(unittest.TestCase):
    def test_support_includes_all_and_only_admissible_pairs(self):
        expected = {(t, min(t, stop), int(t <= stop))
                    for t in range(0, 86, 5) for stop in range(10, 81, 5)}
        self.assertEqual(set(support()), expected)
        self.assertEqual(len(support()), len(expected))

    def test_early_hits_late_hits_and_censored_misses(self):
        # Reference target r=100 yields u=100/180 and desired work 85.
        # A censored miss has no continuation reward, even though 85-10 < 85.
        rows = [(0, 0, 1), (5, 5, 1), (10, 10, 1), (15, 10, 0),
                (80, 80, 1), (85, 80, 0)]
        x, y = terms(rows, 100/180, 4, .85)
        free, _ = terms(rows, 100/180, 0, .85)
        np.testing.assert_allclose(180*x, [-85, -80, -75, -66, -1, 14])
        np.testing.assert_allclose(180*y, [100, 95, 90, -10, 20, -80])
        np.testing.assert_allclose(180*(x-free), [0, 0, 0, 4, 4, 4], atol=1e-12)

    def test_target_saturation_and_time_sensitivity(self):
        # At r=40, delays beyond 34 and misses have identical oracle value.
        rows = [(10, 10, 1), (15, 15, 1), (45, 10, 0), (85, 10, 0)]
        x, y = terms(rows, 1/3, 4, .85, t=10)
        later, baseline = terms(rows, 1/3, 4, .85, t=15)
        np.testing.assert_allclose(120*x, [-24, -15, 14, 14])
        np.testing.assert_allclose(120*later, [-24, -19, 15, 19])
        np.testing.assert_array_equal(y, baseline)

    def test_bet_positivity_and_endpoint_minorant(self):
        rows = support()
        theta = np.linspace(0, 1, 9)
        def directions(u):
            x, y = terms(rows, u, 4, .85)
            return np.outer(x, 1-theta) + np.outer(y, theta)

        saw_strict = False
        for j in range(8):
            left, right = j/8, (j+1)/8
            a, b = directions(left), directions(right)
            norm = np.maximum(1e-5, -np.minimum(a.min(axis=0), b.min(axis=0)))
            for fraction in (0, .25, .5, .75, 1):
                u = (1-fraction)*left + fraction*right
                z = directions(u)
                chord = (1-fraction)*a + fraction*b
                self.assertTrue(np.all(z >= chord - 1e-14))
                saw_strict |= bool(np.any(z > chord + 1e-5))
                factors = 1 + .97*z/norm
                self.assertGreaterEqual(float(factors.min()), .03 - 1e-12)
                # A single copy of each possible outcome forms a synthetic sample.
                wealth = np.log(factors).sum(axis=0)
                bound = np.minimum(np.log1p(.97*a/norm).sum(axis=0),
                                   np.log1p(.97*b/norm).sum(axis=0))
                self.assertTrue(np.all(wealth >= bound - 1e-10))
        self.assertTrue(saw_strict)

    def test_exact_boundary_null_by_binomial_enumeration(self):
        # Baseline runs until 80. T=20 with probability 54/61, otherwise a miss.
        # R_baseline=820/27 and R_oracle=697/27=0.85 R_baseline exactly.
        # The shared population witness 41/149 lies strictly inside (2/8,3/8).
        hit, miss = (20, 20, 1), (85, 80, 0)
        p, u, n = 54/61, 41/149, 64
        x, y = terms([hit, miss], u, 4, .85)
        for values in (x, y):
            self.assertAlmostEqual(p*values[0] + (1-p)*values[1], 0, places=14)

        # A fixed direction and bet, with known-support normalization, yields
        # exactly unit expected capital at the boundary. The adaptive minimum
        # need only have expected capital at most one.
        def payoffs(rows, v):
            first, second = terms(rows, v, 4, .85)
            return .75*first + .25*second

        norm = max(1e-5, -min(payoffs(support(), v).min() for v in (.25, .375)))
        a, b = 1 + .97*payoffs([hit, miss], u)/norm
        masses, fixed, selected = [], [], []
        for k in range(n+1):
            weights = {state: count for state, count in [(hit, k), (miss, n-k)] if count}
            masses.append(math.comb(n, k)*p**k*(1-p)**(n-k))
            fixed.append(a**k*b**(n-k))
            selected.append(math.exp(score(weights, m=8, directions=4)))
        self.assertAlmostEqual(math.fsum(masses), 1, places=13)
        self.assertAlmostEqual(math.fsum(q*v for q, v in zip(masses, fixed)), 1, places=11)
        self.assertLessEqual(math.fsum(q*v for q, v in zip(masses, selected)), 1 + 1e-11)
        rejected = math.fsum(q for q, v in zip(masses, selected) if v >= 20)
        self.assertGreater(rejected, 0)  # test is not identically powerless
        self.assertLessEqual(rejected, .05)

    def test_input_order_does_not_affect_scores(self):
        sample = {(0, 0, 1): 2, (15, 10, 0): 6, (35, 35, 1): 19, (85, 80, 0): 5}
        for paired in (True, False):
            kwargs = dict(m=12, directions=8, paired=paired)
            a = score(sample, **kwargs)
            b = score(dict(reversed(list(sample.items()))), **kwargs)
            self.assertTrue(math.isfinite(a))
            self.assertAlmostEqual(a, b, places=11)


if __name__ == "__main__":
    unittest.main()
