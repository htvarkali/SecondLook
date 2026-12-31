"""Exact tests of the fixed-order bound, with no training or external data."""

from fractions import Fraction
from itertools import combinations
from math import comb
import unittest


def masks(size, count):
    for subset in combinations(range(size), count):
        yield sum(1 << i for i in subset)


def fixed_value(k, m, d):
    return k + Fraction(d * (m + 1), d + 1) - Fraction(d, (k - d + 1) * comb(m, d))


class TestOrderSeparation(unittest.TestCase):
    def test_all_orders(self):
        # By relabeling, use the identity permutation and vary the old group.
        for n in range(4, 10):
            for k in range(2, n - 1):
                m = n - k
                placements = list(masks(n, k))
                for d in range(1, min(k, m)):
                    old = (1 << k) - 1
                    base = [p for p in placements if (p & ~old).bit_count() <= d]
                    total = sum(p.bit_length() for p in base)
                    z = len(base)
                    adaptive = Fraction(total, z)
                    lower = Fraction(total - k - d, z - 1)
                    self.assertGreater(lower, adaptive)
                    for group in placements:
                        costs = [p.bit_length() for p in placements
                                 if (p & ~group).bit_count() <= d]
                        self.assertEqual(len(costs), z)
                        self.assertGreaterEqual(sum(costs), total + max(0, group.bit_length() - k - d))
                        self.assertGreaterEqual(Fraction(sum(costs) - group.bit_length(), z - 1), lower)
                    if k >= d * (d + 1):
                        group = ((1 << (k - d)) - 1) | (((1 << d) - 1) << k)
                        means = []
                        for a in range(d + 1):
                            costs = [p.bit_length() for p in placements
                                     if (p & ~group).bit_count() == a]
                            means.append(Fraction(sum(costs), len(costs)))
                        self.assertEqual(max(means), fixed_value(k, m, d))
                        if d == 1:
                            self.assertEqual(max(means), lower)

    def test_prefix_optimum(self):
        # Enumerate every feasible prefix composition, including the threshold K=d(d+1).
        for d in range(1, 7):
            for k in (d * (d + 1), d * (d + 1) + 3):
                for m in (d + 1, d + 7):
                    means = []
                    for a in range(d + 1):
                        possibilities = comb(k, a) * comb(m, a)
                        tails = k * possibilities
                        for t in range(k, k + m):
                            def covered(x):
                                return comb(x, k - a) * comb(t - x, a)

                            count = covered(min(k, t - d))
                            tails += possibilities - count
                            if a == d:
                                choices = range(max(0, t - m), min(k, t) + 1)
                                self.assertEqual(count, max(map(covered, choices)))
                        means.append(Fraction(tails, possibilities))
                    self.assertEqual(max(means), means[-1])
                    self.assertEqual(means[-1], fixed_value(k, m, d))


if __name__ == "__main__":
    unittest.main()
