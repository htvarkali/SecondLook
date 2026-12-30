"""Compare free monitoring with a primal LP on entire binary prefixes."""

import unittest
from fractions import Fraction as Q
from itertools import product
from math import comb
from random import Random

from scipy.optimize import linprog
from spending import exact_free, marginal, power


def path_lp(N, T, K, prices, risk):
    words = [word for n in prices for word in product([0, 1], repeat=n)]

    def mass(k, x):
        a = k - sum(x)
        return comb(N - len(x), a) / comb(N, k) if 0 <= a <= N - len(x) else 0

    # Each variable is unconditional coin mass for first rejection at this word,
    # given that the latent sequence starts with the word. No per-stage monotonicity.
    coeff = [-prices[len(x)] * mass(K, x) for x in words]
    A = [[int(path[: len(x)] == x) for x in words] for path in product([0, 1], repeat=max(prices))]
    b = [1] * len(A)
    for k in range(T, N + 1):
        A.append([mass(k, x) for x in words])
        b.append(float(risk))
    result = linprog(coeff, A_ub=A, b_ub=b, method="highs")
    if not result.success:
        raise ArithmeticError(result.message)
    return -result.fun


class TestSpending(unittest.TestCase):
    def test_gap(self):
        self.assertEqual(power(4, 2, 1, 1, Q(1, 6)), Q(1, 4))
        self.assertEqual(power(4, 2, 1, 2, Q(1, 6)), Q(1, 2))
        self.assertEqual(exact_free(4, 2, 1, {1: 3, 2: 2}, Q(1, 6)), 1)
        self.assertEqual(marginal(4, 2, 1, {1: 3, 2: 2}, Q(1, 6)), Q(5, 4))

    def test_matches_all_histories(self):
        rng = Random(712859)
        for i in range(120):
            N = rng.randint(3, 8)
            T = rng.randrange(1, N)
            K = rng.randrange(T)
            alpha = Q(1, [2, 4, 7, 100][i % 4])
            grid = sorted(rng.sample(range(1, N), rng.randint(1, N - 1)))
            prices = dict(zip(grid, sorted([rng.randint(0, 30) for _ in grid], reverse=True)))
            exact = exact_free(N, T, K, prices, alpha)
            self.assertAlmostEqual(float(exact), path_lp(N, T, K, prices, alpha), places=7)
            self.assertLessEqual(exact, marginal(N, T, K, prices, alpha))
            self.assertGreaterEqual(
                exact, max(g * power(N, T, K, n, alpha) for n, g in prices.items())
            )


if __name__ == "__main__":
    unittest.main()
