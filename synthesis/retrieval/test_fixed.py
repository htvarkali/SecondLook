"""Small exact checks for FIXED.md. Run with python3 -B test_fixed.py."""

from fractions import Fraction as Q
from itertools import combinations, combinations_with_replacement, product
from math import comb
import unittest


def choose(n, k):
    return comb(n, k) if 0 <= k <= n else 0


def classes(k, m, d, old, outside):
    weights = [comb(k, a) * comb(m, a) * Q(outside, old) ** a
               for a in range(d + 1)]
    means = [Q(a * (m + 1), a + 1) for a in range(d + 1)]
    mu = sum(w * c for w, c in zip(weights, means)) / sum(weights)
    return weights, means, mu


def moments(h, d):
    k = len(h)
    return [sum(p * choose(i, k - a - 1) * choose(j, a)
                for i, row in enumerate(h) for j, p in enumerate(row))
            for a in range(d + 1)]


def costs(h, d, old, outside):
    k, m = len(h), len(h[0])
    x = moments(h, d)
    return [old * k + outside * Q(a * (m + 1), a + 1)
            + (outside * x[a] - old * (x[a - 1] if a else 0))
            / Q(comb(k, a) * comb(m, a))
            for a in range(d + 1)]


def actual_bills(k, m, old, outside):
    """Enumerate interleavings, then stop at the last target of each placement."""
    for inside in combinations(range(k + m), k):
        other = tuple(i for i in range(k + m) if i not in inside)
        h = [[int(j < i) for j in other] for i in inside]
        prefix = []
        paid = 0
        for i in range(k + m):
            paid += old if i in inside else outside
            prefix.append(paid)
        bills = []
        for a in range(min(k, m) + 1):
            values = [prefix[max(xs + ys)] for xs in combinations(inside, k - a)
                      for ys in combinations(other, a)]
            bills.append(Q(sum(values), len(values)))
        yield h, bills


def best_two_class_mixture(points):
    """An optimum minimizes one endpoint or equalizes both bills on an edge."""
    best = min(max(x, y) for x, y in points)
    for (x, y), (u, v) in combinations(points, 2):
        if (x - y) * (u - v) < 0:
            p = Q(v - u, x - y + v - u)
            best = min(best, p * x + (1 - p) * u)
    return best


def game_value(payoffs):
    """Exact finite-game cross-check, using the positive-payoff LP and Bland pivots.

    Maximize total order weight subject to each class's weighted bill <= 1.
    Normalizing these weights gives the searcher's optimal distribution.
    The reciprocal of the optimum is the minimax bill.
    """
    payoffs = list(zip(*payoffs))
    n = len(payoffs[0])
    nonbasic = list(range(n))
    basic = list(range(n, n + len(payoffs)))
    # Each basic quantity is its row's constant plus the nonbasic terms.
    rows = [[Q(1)] + [-v for v in bill] for bill in payoffs]
    objective = [Q(0)] + [Q(1)] * n
    while any(v > 0 for v in objective[1:]):
        col = min((j for j in range(1, n + 1) if objective[j] > 0),
                  key=lambda j: nonbasic[j - 1])
        _, _, leaving = min((-row[0] / row[col], basic[i], i)
                            for i, row in enumerate(rows) if row[col] < 0)
        pivot = rows[leaving]
        replacement = [-v / pivot[col] for v in pivot]
        replacement[col] = 1 / pivot[col]
        for row in rows + [objective]:
            if row is not pivot and row[col]:
                factor, row[col] = row[col], Q(0)
                row[:] = [v + factor * x for v, x in zip(row, replacement)]
        rows[leaving] = replacement
        basic[leaving], nonbasic[col - 1] = nonbasic[col - 1], basic[leaving]
    return 1 / objective[0]


def gap_bound(k, m, d, old, outside):
    w, c, mu = classes(k, m, d, old, outside)
    r = Q(outside, old)
    target = [sum(w[b] * (mu - c[b]) for b in range(a + 1)) / r ** a
              for a in range(d)]
    offset, extra = 1, 0
    if d > 1:
        factor = Q(k - d + 2, d * (d - 1))
        offset = factor * target[d - 2]
        extra = factor * sum(w[:d - 1]) / r ** (d - 2)
    penalty = max(0, Q(d * d, k - d) - r)
    denominator = w[d] / r ** (d - 1) + extra + penalty * sum(w) / r ** d
    return outside * max(0, target[d - 1] - offset) / denominator


class TestFixedOrders(unittest.TestCase):
    def test_exchange_formula_on_every_interleaving(self):
        for k, m in product(range(1, 5), repeat=2):
            d = min(k, m)
            for old, outside in [(1, 1), (2, 5), (7, 1)]:
                w, _, mu = classes(k, m, d, old, outside)
                value = old * k + outside * mu
                for h, actual in actual_bills(k, m, old, outside):
                    self.assertEqual(costs(h, d, old, outside), actual)
                    self.assertEqual(sum(a * b for a, b in zip(w, actual)),
                                     value * sum(w))

    def test_single_correction_program_and_threshold(self):
        for k, m in product(range(2, 5), repeat=2):
            threshold = k * m * (m - 1) // 2
            for old, outside in [(1, 3), (threshold - 1, 1),
                                 (threshold, 1), (threshold + 1, 1)]:
                actual = {tuple(row[:2]) for _, row in actual_bills(k, m, old, outside)}
                best = best_two_class_mixture(actual)
                q = [outside * Q(m + 1, 2)
                     + Q(outside * (k - 1) * comb(j, 2) - old * j, k * m)
                     for j in range(m + 1)]
                scalar = min(best_two_class_mixture([(outside * j, q[j]),
                                                       (outside * (j + 1), q[j + 1])])
                             for j in range(m))
                self.assertEqual(best, old * k + scalar)
                _, _, mu = classes(k, m, 1, old, outside)
                value = old * k + outside * mu
                self.assertGreaterEqual(best, value)
                self.assertEqual(best == value, old >= outside * threshold)
                if old <= (k - 1) * outside:
                    self.assertEqual(best - value, gap_bound(k, m, 1, old, outside))

    def test_independent_finite_games_and_lower_bound(self):
        for k, m in [(2, 2), (3, 3), (3, 4), (4, 3), (4, 4), (5, 5)]:
            for old, outside in [(1, 1), (1, 3), (6, 1), (100, 1)]:
                bills = [row for _, row in actual_bills(k, m, old, outside)]
                for d in range(1, min(k, m) + 1):
                    fixed = game_value([row[:d + 1] for row in bills])
                    _, _, mu = classes(k, m, d, old, outside)
                    gap = fixed - old * k - outside * mu
                    if k == m == 4 and d == 3 and outside == 1 and old in (1, 100):
                        expected = Q(31, 3864) if old == 1 else Q(635, 759942191688)
                        self.assertEqual(gap, expected)
                    if d == min(k, m):
                        self.assertEqual(gap, 0)
                        continue
                    bound = gap_bound(k, m, d, old, outside)
                    self.assertGreaterEqual(gap, bound)
                    self.assertEqual(gap > 0, bound > 0)

    def test_relative_savings_with_common_work(self):
        def last_hit(n, s):
            total = sum(max(subset, default=0)
                        for subset in combinations(range(1, n + 1), s))
            return Q(total, comb(n, s))

        for k, m in product(range(1, 6), range(6)):
            for old, outside in [(1, 1), (100, 1), (1, 100)]:
                for d in range(min(k, m) + 1):
                    _, c, mu = classes(k, m, d, old, outside)
                    value = old * k + outside * mu
                    upper = old * k + outside * c[d]
                    required = old * last_hit(k, k - d) + outside * last_hit(m, d)
                    missing = Q(old * d, k - d + 1)
                    self.assertEqual(required, upper - missing)
                    self.assertGreaterEqual(value, required)
                    difference = min(missing, Q(d * max(old, outside), k + 1))
                    for common in (0, 37):
                        ceiling = difference / (upper + common)
                        self.assertLessEqual((upper - value) / (upper + common), ceiling)
                        self.assertLessEqual(ceiling, min(Q(d, k * (k - d + 1)),
                                                          Q(1, k + 1)))

    def test_two_corrections(self):
        for k, m in product(range(3, 11), repeat=2):
            for old, outside in [(1, 1), (100, 1), (1, 10), (6, 1), (5, 1)]:
                w, c, mu = classes(k, m, 2, old, outside)
                x1 = Q(old, outside) * sum(w[b] * (mu - c[b]) for b in range(2))
                self.assertEqual(2 * x1 <= k * mu, k == m == 3 and old >= 6 * outside)
                if 2 * x1 <= k * mu:
                    p, q = x1 / 3, mu - x1 / 3
                    self.assertTrue(0 <= p <= q <= 1)
                    h = [[0, 0, 0], [p, p, 0], [q, p, 0]]
                    self.assertEqual(costs(h, 2, old, outside),
                                     [k * old + outside * mu] * 3)

    def test_target_moments_violate_order_constraint(self):
        for d in range(3, 9):
            for k, m in product(range(d + 1, d + 6), repeat=2):
                for old, outside in [(1, 1), (1, 100), (10000, 1)]:
                    w, c, mu = classes(k, m, d, old, outside)
                    required = [sum(w[b] * (mu - c[b]) for b in range(a + 1))
                                * Q(old, outside) ** a for a in (d - 2, d - 1)]
                    self.assertGreater(d * (d - 1) * required[1],
                                       (k - d + 2) * required[0])

    def test_all_bayes_optimal_words_obey_order_constraint(self):
        for d in range(3, 6):
            for k in range(d + 1, d + 4):
                for counts in combinations_with_replacement(range(d + 1), k):
                    h = [[int(j < n) for j in range(d + 1)] for n in counts]
                    x = moments(h, d)
                    self.assertEqual(x[d], 0)
                    self.assertLessEqual(d * (d - 1) * x[d - 1],
                                         (k - d + 2) * x[d - 2])

    def test_boundary_examples(self):
        h = [[0, 0, 0], [Q(98, 199), Q(98, 199), 0],
             [Q(106, 199), Q(98, 199), 0]]
        self.assertEqual(moments(h, 2), [Q(204, 199), Q(294, 199), 0])
        self.assertEqual(costs(h, 2, 10, 1), [30 + Q(204, 199)] * 3)
        w, c, mu = classes(3, 3, 2, 4, 1)
        x1 = 4 * sum(w[b] * (mu - c[b]) for b in range(2))
        self.assertEqual(x1, Q(150, 61))
        self.assertEqual(3 * mu / 2, Q(144, 61))

    def test_threshold_rounding(self):
        # Every monotone 2x3 matrix on the grid 0, 1/3, 2/3, 1.
        rows = list(combinations_with_replacement(range(4), 3))
        for first, last in product(rows, repeat=2):
            if any(a > b for a, b in zip(first, last)):
                continue
            h = [[Q(x, 3) for x in reversed(row)] for row in (first, last)]
            summed = [Q(0)] * 3
            for level in range(1, 4):
                draw = [[int(3 * p >= level) for p in row] for row in h]
                realized = costs(draw, 2, 5, 3)
                summed = [a + b for a, b in zip(summed, realized)]
            self.assertEqual([x / 3 for x in summed], costs(h, 2, 5, 3))


if __name__ == "__main__":
    unittest.main()
