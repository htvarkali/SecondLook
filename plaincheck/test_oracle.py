"""Compare the single-look power calculation with finite linear programs."""

import unittest
from fractions import Fraction
from math import comb

import numpy as np
from grid_probe import GRID
from oracle import boundary, evaluate, probabilities
from scipy.optimize import linprog
from scipy.stats import hypergeom


class OneLook(unittest.TestCase):
    def test_small_populations(self):
        for N, t in ((9, 3), (12, 7), (17, 5)):
            for n in (1, N // 2, N - 1):
                b, q = boundary(N, t, n)
                self.assertTrue(0 <= q < 1)
                x = np.arange(n + 1)
                rule = (x < b).astype(float)
                rule[b] = float(q)
                pmf = hypergeom.pmf(x[None, :], N, np.arange(N + 1)[:, None], n)
                self.assertLessEqual(max(pmf[t:] @ rule), 0.01 + 1e-12)
                for k in range(t):
                    opt = linprog(
                        -pmf[k],
                        A_ub=pmf[t:],
                        b_ub=np.full(N + 1 - t, 0.01),
                        bounds=(0, 1),
                        method="highs",
                    )
                    self.assertTrue(opt.success)
                    self.assertAlmostEqual(-opt.fun, probabilities(N, t, n, k), places=10)

    def test_exact_nulls(self):
        for t in (486, 117):
            for n in GRID:
                b, q = boundary(6000, t, n)
                numerator = sum(comb(n, i) * comb(6000 - n, t - i) for i in range(b)) + q * comb(
                    n, b
                ) * comb(6000 - n, t - b)
                self.assertEqual(numerator / comb(6000, t), Fraction(1, 100))

    def test_free_bypass_and_finish(self):
        # Full costs 10. At look 1, reject costs 2 and finish 14.
        # At look 2, reject costs 12 and finish 9, so always finish there.
        prices = np.array([10, 2, 14, 12, 9])
        power = np.array([[0.5, 0], [1.0, 0.0]])
        fixed, any_length = evaluate(prices, power, 100)
        np.testing.assert_allclose(fixed, [2, 2])
        self.assertEqual(any_length, 3)
