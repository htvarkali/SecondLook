"""Independent primal LP over arbitrary rejection probabilities, including nonmonotone rules."""

import unittest
from fractions import Fraction
from math import comb
from random import Random

from capped import bounded
from frontier import ceiling, solve
from scipy.optimize import linprog


def brute(N, T, K, F, menu, budget, cap=None):
    # Variable u_n is length mass. v_nx is length mass * rejection chance at x.
    def prob(k, n, x):
        if x > k or n - x > N - k:
            return 0
        return comb(k, x) * comb(N - k, n - x) / comb(N, n)

    cols = [(n, None) for n in menu] + [(n, x) for n in menu for x in range(n + 1)]
    obj = [c - F if x is None else (r - c) * prob(K, n, x) for n, x in cols for r, c in [menu[n]]]
    A = [[int(x is None) for n, x in cols]]
    b = [1]
    for i, (n, x) in enumerate(cols):
        if x is not None:
            row = [0] * len(cols)
            row[i] = 1
            row[cols.index((n, None))] = -1
            A.append(row)
            b.append(0)
    for k in range(T, N + 1):
        A.append([0 if x is None else prob(k, n, x) for n, x in cols])
        b.append(float(budget))
        if cap is not None:
            for j in menu:
                A.append(
                    [
                        0 if j != n else (-float(cap) if x is None else prob(k, n, x))
                        for n, x in cols
                    ]
                )
                b.append(0)
    result = linprog(obj, A_ub=A, b_ub=b, method="highs")
    if not result.success:
        raise ArithmeticError(result.message)
    return -result.fun


class TestExact(unittest.TestCase):
    def test_witness(self):
        self.assertEqual(solve(16, 2, 0, 16, {13: (13, 16), 14: (14, 16)}), (2, Fraction(21, 10)))
        self.assertEqual(solve(4, 3, 2, 4, {1: (1, 6)}), (0, Fraction(3, 100)))

    def test_joint_sharpness(self):
        # a=(10-2)/10=4/5, alpha=1/10, G=2, D=3, F=38
        menu = {1: (1, 41), 9: (36, 41)}
        self.assertEqual(bounded(10, 2, 0, 38, menu, Fraction(1, 2), Fraction(1, 10)), 6)

    def test_unrestricted(self):
        rng = Random(9507)
        for i in range(90):
            N = rng.randrange(3, 16)
            T = rng.randrange(1, N)
            K = rng.randrange(T)
            F = rng.randrange(1, 35)
            menu = {
                n: (rng.randrange(21), rng.randrange(36))
                for n in rng.sample(range(1, N), min(N - 1, 4))
            }
            a = Fraction(1, (2, 7, 100)[i % 3])
            g, h = solve(N, T, K, F, menu, a)
            self.assertAlmostEqual(float(h), brute(N, T, K, F, menu, a), places=7)
            cap = (1 + a) / 2
            self.assertEqual(g, bounded(N, T, K, F, menu, a, a))
            self.assertEqual(h, bounded(N, T, K, F, menu, 1, a))
            clipped = bounded(N, T, K, F, menu, cap, a)
            self.assertAlmostEqual(float(clipped), brute(N, T, K, F, menu, a, cap), places=7)
            D = max(0, max(c - F for r, c in menu.values()))
            self.assertTrue(g <= clipped <= h and clipped <= (2 - a / cap) * g + (1 - a / cap) * D)
            self.assertTrue(0 <= g <= h <= (2 - a) * g + (1 - a) * D)

    def test_hits(self):
        z = ceiling(16, 2, [0, 2, 2], 16, {13: (13, 16), 14: (14, 16)}, Fraction(2), 1)
        self.assertEqual(z["shared"], Fraction(21, 5))
        self.assertEqual(z["raw"], Fraction(108, 25))
        self.assertEqual(z["B"], Fraction(159, 10))
        with self.assertRaises(ValueError):
            ceiling(16, 2, [1], 16, {13: (13, 16)}, 0, 1)
        with self.assertRaises(ValueError):
            solve(16, 2, 2, 16, {13: (13, 16)})
