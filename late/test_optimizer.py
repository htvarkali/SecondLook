"""Cross-check the numerical optimizer against tiny exact experiments."""

import itertools
import unittest
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from optimizer import expected, fit, risk


def brute(size, k, grid, cuts):
    outcomes = []
    for positions in itertools.combinations(range(size), k):
        outcomes.append(
            next((size - n for n, c in zip(grid, cuts) if sum(i < n for i in positions) <= c), 0)
        )
    return Fraction(sum(v > 0 for v in outcomes), len(outcomes)), float(np.mean(outcomes))


class OptimizerTest(unittest.TestCase):
    def test_risk_and_cost(self):
        for k in range(1, 9):
            grid = [2, 4, 6]
            for cuts in itertools.product(*[range(-1, min(k, n + 1)) for n in grid]):
                r, v = brute(8, k, grid, cuts)
                self.assertEqual(risk(8, k, grid, cuts), r)
                p = dict(grid=grid, safe=cuts, other=cuts, other_ticks=0, ticks=1)
                save, pr = expected(8, [k], p)
                self.assertAlmostEqual(save[0], v)
                self.assertAlmostEqual(pr[0], float(r))

    def test_unrestricted_lp(self):
        # All prefix histories at n=1,3. A variable records the probability of
        # stopping at that prefix, including survival, conditional on the string.
        for target, counts in [(1, [0]), (2, [0, 1, 1]), (4, [1, 3]), (5, [2, 4])]:
            strings = ["0", "1"] + [format(i, "03b") for i in range(8)]
            a, b = [], []
            for j in range(2, 10):
                row = np.zeros(10)
                row[[int(strings[j][0]), j]] = 1
                a.append(row)
                b.append(1.0)
            p = np.zeros((6, 10))
            for k in range(6):
                paths = list(itertools.combinations(range(5), k))
                for hits in paths:
                    word = "".join(str(int(i in hits)) for i in range(5))
                    for n in [1, 3]:
                        p[k, strings.index(word[:n])] += 1 / len(paths)
            a.extend(p[target:])
            b.extend([0.2] * (6 - target))
            solution = linprog(
                -p[counts].mean(axis=0) * [5 - len(s) for s in strings],
                A_ub=a,
                b_ub=b,
                bounds=(0, 1),
            )
            self.assertTrue(solution.success)
            rule = fit(5, target, [1, 3], counts, Fraction(1, 5))
            self.assertAlmostEqual(
                rule["development_images_saved_per_failure"], -solution.fun, places=7
            )
            save, level = expected(5, range(6), rule)
            self.assertAlmostEqual(save[counts].mean(), -solution.fun, places=7)
            self.assertTrue(max(level[target:]) <= 0.2 + 1e-10)

    def test_visits(self):
        p = dict(grid=[1, 2, 3], safe=[-1, 0, 0], other=[0, 0, 1], other_ticks=1, ticks=2)
        gain, prob, visits = expected(5, [0, 5], p, include_looks=True)
        np.testing.assert_allclose(gain, [3.5, 0])
        np.testing.assert_allclose(prob, [1, 0])
        np.testing.assert_allclose(visits, [1, 2.5])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            fit(5, 2, [3, 1], [1])
        with self.assertRaises(ValueError):
            fit(5, 2, [1, 3], [2])
        with self.assertRaises(ValueError):
            risk(5, 2, [1, 3], [0, 2])
