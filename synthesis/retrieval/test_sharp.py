"""Synthetic checks for SHARP.md. The LP uses labeled items, including surplus errors."""

from fractions import Fraction
from itertools import combinations, permutations
from math import comb, pi, sqrt
import unittest

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def weights(k, m, d):
    counts = [comb(k, a) * comb(m, a) for a in range(d + 1)]
    mean = Fraction(sum(a * w for a, w in enumerate(counts)), sum(counts))
    return counts, mean


def central_ratio(d):
    return Fraction(comb(4 * d, 2 * d), comb(2 * d, d) ** 2)


def hold_probabilities(k, m, d):
    counts, mean = weights(k, m, d)
    hold = [Fraction(0)] * (d + 2)
    tail = 0
    for j in range(d, 0, -1):
        tail += (j - mean) * counts[j]
        hold[j] = k * tail / (j * j * counts[j])
    return hold


def game_values(k, m, d, cuts, prices):
    """Solve fixed-order and perfect-recall minimax LPs without group reduction."""
    n = k + m
    old = (1 << k) - 1
    cases = tuple(h for h in range(1 << n)
                  if h.bit_count() >= k and (old & ~h).bit_count() <= d)

    # One LP variable per strategy (or action sequence), then the cost ceiling.
    def solve(costs, flows, rhs, columns):
        def matrix(entries, rows):
            i, j, x = zip(*entries)
            return coo_matrix((x, (i, j)), shape=(rows, columns + 1)).tocsr()

        costs.extend((i, columns, -1) for i in range(len(cases)))
        result = linprog([0] * columns + [1], A_ub=matrix(costs, len(cases)),
                         b_ub=np.zeros(len(cases)), A_eq=matrix(flows, len(rhs)),
                         b_eq=rhs, method="highs")
        if not result.success:
            raise AssertionError(result.message)
        return result.fun

    bits = tuple(1 << i for i in range(n))
    costs, flows = [], []
    for col, order in enumerate(permutations(bits)):
        flows.append((0, col, 1))
        for i, case in enumerate(cases):
            bill = 0
            for u, price in zip((0,) + cuts[:-1], prices):
                if (case & sum(order[:u])).bit_count() < k:
                    bill += price
            if bill:
                costs.append((i, col, bill))
    fixed = solve(costs, flows, [1], len(flows))

    # At each observed history, split the incoming realization weight across
    # next batches. Different observed bit strings may choose different splits.
    costs, flows, rhs = [], [], []
    columns = 0

    def visit(stage, unseen, active, parent):
        nonlocal columns
        row = len(rhs)
        rhs.append(int(parent is None))
        if parent is not None:
            flows.append((row, parent, -1))
        length = cuts[stage] - (n - len(unseen))
        for batch in combinations(unseen, length):
            col = columns
            columns += 1
            flows.append((row, col, 1))
            bought = sum(batch)
            rest = tuple(bit for bit in unseen if not (bit & bought))
            remaining = sum(rest)
            branches = {}
            for i in active:
                if prices[stage]:
                    costs.append((i, col, prices[stage]))
                if (cases[i] & ~remaining).bit_count() < k:
                    branches.setdefault(cases[i] & bought, []).append(i)
            for group in branches.values():
                visit(stage + 1, rest, group, col)

    visit(0, bits, range(len(cases)), None)
    return fixed, solve(costs, flows, rhs, columns)


class SharpOrderTest(unittest.TestCase):
    def test_cap_supremum_exact(self):
        for d in range(1, 13):
            ratio = 1 + 1 / (1 + 2 * central_ratio(d))
            for k in range(d, 3 * d + 1):
                for m in range(d, 3 * d + 1):
                    counts, mean = weights(k, m, d)
                    full = Fraction(k * m, k + m)
                    factor = min(d, full) / mean
                    balanced = k == m == 2 * d
                    self.assertLessEqual(factor, ratio)
                    self.assertEqual(factor == ratio, balanced)
                    if d <= full:
                        for a in range(1, d + 1):
                            comparison = Fraction((2 * d - a + 1) ** 2, a * a)
                            actual = Fraction(counts[a], counts[a - 1])
                            self.assertGreaterEqual(actual, comparison)
                            self.assertEqual(actual == comparison, balanced)
        self.assertEqual(1 + 1 / (1 + 2 * central_ratio(1)), Fraction(5, 4))
        self.assertEqual(1 + 1 / (1 + 2 * central_ratio(2)), Fraction(53, 44))

    def test_reverse_products_exact(self):
        # Include panels directly on KM=d(K+M), with and without balance.
        for d in range(1, 9):
            by_v = {}
            for k in range(d + 1, 3 * d + 1):
                for m in range(k, 3 * d + 1):
                    if k * m > d * (k + m):
                        continue
                    counts, _ = weights(k, m, d)
                    v = Fraction((k - d) * (m - d), k * m)
                    prefix, cap = Fraction(1), Fraction(1)
                    rhs = 1 / v + d
                    for j in range(1, d + 1):
                        den = d * j + (d - j) ** 2 * v
                        cap *= (d - j + 1) ** 2 * v / den
                        nxt = prefix * (d - j) ** 2 * v / den
                        self.assertEqual(cap, d * v * (prefix - nxt) / j)
                        self.assertGreaterEqual(Fraction(counts[d - j], counts[d]), cap)
                        rhs -= d * nxt / (j * (j + 1))
                        prefix = nxt
                    self.assertEqual(prefix, 0)
                    actual = sum(counts) / (v * counts[-1])
                    self.assertGreaterEqual(actual, rhs)
                    self.assertEqual(actual == rhs, k * m == d * (k + m))
                    by_v[v] = rhs
            self.assertEqual(max(by_v), Fraction(1, 4))
            ordered = [by_v[v] for v in sorted(by_v)]
            self.assertTrue(all(a > b for a, b in zip(ordered, ordered[1:])))

    def test_cap_decay(self):
        for d in range(1, 81):
            multiplier = central_ratio(d + 1) / central_ratio(d)
            self.assertEqual(multiplier - 1,
                             Fraction(8 * d**2 + 7 * d + 1, 2 * (2 * d + 1)**3))
        # Numerical sanity check of the leading constant, not an asymptotic proof.
        d = 4096
        scaled = sqrt(2 * pi * d) / float(1 + 2 * central_ratio(d))
        self.assertLess(abs(scaled - 1), .007)

    def test_universal_and_small_turnover_bounds_exact(self):
        for k in range(1, 26):
            for m in range(1, 26):
                full = Fraction(k * m, k + m)
                for d in range(1, min(k, m) + 1):
                    counts, mean = weights(k, m, d)
                    factor = min(d, full) / mean
                    self.assertTrue(1 <= factor <= Fraction(5, 4))
                    missing = (k - d) * (m - d) * counts[-1]
                    self.assertEqual(1 - mean / full, Fraction(missing, k * m * sum(counts)))
                    if d == min(k, m):
                        self.assertEqual(factor, 1)
                    if d == 1 and min(k, m) >= 2:
                        self.assertEqual(factor, 1 + Fraction(1, k * m))
                    if d <= full:
                        denom = (k + 1) * (m + 1) - d * (k + m + 2)
                        self.assertGreater(denom, 0)
                        self.assertLessEqual(1 - mean / d, Fraction(d, denom))
        self.assertEqual(weights(2, 2, 1)[1], Fraction(4, 5))
        self.assertLessEqual(1 - weights(100, 100, 5)[1] / 5, Fraction(5, 9191))

    def test_all_cuts_exact(self):
        for k in range(1, 10):
            for m in range(1, 10):
                for d in range(1, min(k, m) + 1):
                    counts, mean = weights(k, m, d)
                    full_mean = Fraction(k * m, k + m)
                    for r in range(m):
                        # Count exact-K placements still unresolved at K+r.
                        missed = sum(w - comb(k, a) * comb(r, a)
                                     for a, w in enumerate(counts))
                        prior = Fraction(missed, sum(counts))
                        old = 1 - Fraction(comb(r, d), comb(m, d))
                        uniform = 1 - Fraction(comb(k + r, k), comb(k + m, k))
                        self.assertLessEqual(mean * old, d * prior)
                        self.assertLessEqual(mean * uniform, full_mean * prior)
                        if r == m - 1:
                            self.assertEqual(mean, m * prior)

    def test_equalizer_exact(self):
        for k in range(2, 8):
            for m in range(2, 8):
                for d in range(min(k, m) + 1):
                    hold = hold_probabilities(k, m, d)
                    self.assertTrue(all(0 <= p <= Fraction(k, k + m) for p in hold))
                    target = weights(k, m, d)[1] / m
                    for a in range(d + 1):
                        for b in range(a, m + 1):
                            # First a old items corrected, first b outsiders wrong.
                            # Enumerate the identities last in each group shuffle.
                            total = 0
                            for old in range(k):
                                p = hold[1 + a - (old < a)]
                                for new in range(m):
                                    errors = k - a + b
                                    total += p * (errors - (old >= a) < k)
                                    total += (1 - p) * (errors - (new < b) < k)
                            self.assertEqual(total / (k * m), target if a == b else 0)

    def test_sharp_limit_lp(self):
        for k, m in ((2, 2), (2, 3), (3, 2), (3, 3), (2, 4)):
            n = k + m
            for d in range(min(k, m) + 1):
                with self.subTest(k=k, m=m, d=d):
                    fixed, adaptive = game_values(k, m, d, (k, n - 1, n), (0, 0, 1))
                    self.assertAlmostEqual(fixed, min(d / m, k / n))
                    self.assertAlmostEqual(adaptive, float(weights(k, m, d)[1] / m))

    def test_positive_prices_lp(self):
        for k, m, cuts, prices in (
            (2, 2, (2, 3, 4), (1, 1, 10000)),
            (1, 3, (1, 2, 4), (4, 2, 5)),
            (3, 1, (3, 4), (2, 3)),
            (3, 3, (1, 4, 6), (1, 2, 9)),
            (3, 3, (3, 5, 6), (1, 1, 100)),
            (2, 3, (5,), (2,)),
        ):
            for d in range(min(k, m) + 1):
                fixed, adaptive = game_values(k, m, d, cuts, prices)
                factor = min(d, k * m / (k + m)) / weights(k, m, d)[1] if d else 1
                common = sum(b for u, b in zip((0,) + cuts[:-1], prices) if u < k)
                self.assertGreaterEqual(fixed + 1e-8, adaptive)
                self.assertLessEqual(fixed - common, factor * (adaptive - common) + 1e-8)
                self.assertLess(1 - adaptive / fixed, .2)
                if factor > 1:
                    self.assertLess(fixed / adaptive, factor)
                if k == m == 2 and d == 1:
                    self.assertGreater(1 - adaptive / fixed, .199)

    def test_first_batch_equal_to_k_lp(self):
        # For K=2, M=3 and cuts (2,3,5), the two classes tie at b2=4
        # with b3=1. Exercise both sides and the equality boundary.
        for k, m, cuts, prices in (
            (2, 3, (2, 3, 5), (1, 3, 1)),
            (2, 3, (2, 3, 5), (1, 4, 1)),
            (2, 3, (2, 3, 5), (1, 5, 1)),
            (3, 1, (3, 4), (2, 5)),
            (2, 4, (2, 3, 4, 6), (2, 1, 3, 5)),
        ):
            fixed, adaptive = game_values(k, m, 1, cuts, prices)
            tail = sum(b * (k + m - s) / m for b, s in zip(prices[1:], cuts))
            saving = min(tail / (k * m + 1), prices[1] / (k * m))
            self.assertAlmostEqual(fixed, prices[0] + tail - saving)
            self.assertAlmostEqual(adaptive, prices[0] + tail * k * m / (k * m + 1))


if __name__ == "__main__":
    unittest.main()
