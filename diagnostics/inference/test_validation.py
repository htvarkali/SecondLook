"""Coverage of synthetic laws, conservative arithmetic and the two ablations."""
from fractions import Fraction
import math
import unittest

import numpy as np

if __package__:
    from .certify import lower_bound, PRECISION
    from .pilot import batch_scores, refined_score, refinement, score, six_smallest, terms
    from .validate import (BINARY, BINARY_LAWS, MIXED, MIXED_LAWS, TARGET, binomial_counts,
                          decisions, exact_rate, hoeffding, oracle_ratio, restricted_tail)
else:
    from certify import lower_bound, PRECISION
    from pilot import batch_scores, refined_score, refinement, score, six_smallest, terms
    from validate import (BINARY, BINARY_LAWS, MIXED, MIXED_LAWS, TARGET, binomial_counts,
                          decisions, exact_rate, hoeffding, oracle_ratio, restricted_tail)


class ValidationTest(unittest.TestCase):
    def test_synthetic_truth_and_boundary(self):
        self.assertEqual(oracle_ratio(BINARY, BINARY_LAWS["boundary"]), TARGET)
        self.assertEqual(oracle_ratio(BINARY, BINARY_LAWS["near"]), Fraction(23, 26))
        self.assertEqual([oracle_ratio(MIXED, weights) for weights in MIXED_LAWS.values()],
                         [Fraction(476, 615), Fraction(476, 531), Fraction(119, 110)])
        with self.assertRaises(ValueError):
            oracle_ratio(BINARY, (0, 1))

    def test_invalid_or_missing_support(self):
        for bad in [{}, {(20, 20, 1): 0}, {(20, 20, 1): 1.5}, {(20, 20, 0): 1}]:
            with self.assertRaises(ValueError):
                score(bad)
            with self.assertRaises(ValueError):
                lower_bound(bad)
        for kw in [dict(m=0), dict(directions=-1), dict(stakes=(1,)), dict(rho=1.5)]:
            with self.assertRaises(ValueError):
                batch_scores(BINARY, [[4, 6]], **kw)

    def test_grouped_vs_batch_and_ablation(self):
        counts = [[0, 64], [60, 4], [64, 0]]
        for options in [dict(), dict(paired=False), dict(directions=1), refinement(64)]:
            actual = batch_scores(BINARY, counts, **options)
            expected = []
            for pair in counts:
                group = {state: n for state, n in zip(BINARY, pair) if n}
                expected.append(refined_score(group) if "stakes" in options else score(group, **options))
            np.testing.assert_allclose(actual, expected, atol=1e-11)

    def test_integer_certificate(self):
        group = {(0, 0, 1): 1, (10, 10, 1): 2, (35, 10, 0): 3,
                 (55, 55, 1): 17, (85, 80, 0): 2}
        for refined, h, t in [(False, 4, 10), (True, 4, 10), (True, 0, 15)]:
            log_value = (refined_score if refined else score)(group, h=h, t=t)
            gap = math.exp(log_value) - float(lower_bound(group, refined=refined, h=h, t=t))
            self.assertGreaterEqual(gap, -1e-13)
            self.assertLessEqual(gap, 1/PRECISION + 1e-13)
        self.assertGreater(lower_bound({BINARY[0]: 64}), 20)

    def test_enumerated_rates_and_ablations(self):
        n = 64
        k = np.arange(n+1)
        flags = decisions(BINARY, np.column_stack((k, n-k)))
        flags["restricted"] = restricted_tail(n)
        masses = binomial_counts(n, BINARY_LAWS["boundary"])
        self.assertEqual(sum(masses), 61**n)
        self.assertTrue(all(exact_rate(masses, f) <= Fraction(1, 20) for f in flags.values()))
        rates = {name: exact_rate(binomial_counts(n, (19, 1)), f) for name, f in flags.items()}
        self.assertGreater(rates["paired"], rates["axes"])
        self.assertGreater(rates["paired"], rates["cartesian"])
        self.assertGreater(rates["restricted"], rates["paired"])
        np.testing.assert_array_equal(hoeffding(BINARY, np.array([[0, 128], [100000, 0]])),
                                      [False, True])

    def test_fixed_grid_misses_exact_hedge(self):
        x, y = terms(BINARY, 41/149, 4, .85)
        np.testing.assert_allclose(40*x + 7*y, 0, atol=1e-14)
        self.assertTrue(all(np.any(abs((32-j)*x + j*y) > 1e-8) for j in range(33)))

    def test_aggregation_is_arithmetic_after_exponentiation(self):
        logs = np.log([90, 6, 1, 4, 100, 5, 3, 2])
        self.assertAlmostEqual(math.exp(six_smallest(logs)), 3.5)
        with self.assertRaises(ValueError):
            six_smallest(logs[:-1])


if __name__ == "__main__":
    unittest.main()
