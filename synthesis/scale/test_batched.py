"""Rational checks of adaptive certificate repair at fixed batch prices."""

from fractions import Fraction
from functools import cache
from itertools import combinations
import unittest


def theorem(k, m, sizes, prices):
    first = prices[0]
    tail = sum(prices[1:])
    saving = max(0, tail - prices[1] * (k - 1) * (sizes[0] - k))
    old_first = first + sum(b * Fraction(k + m - s, m)
                            for b, s in zip(prices[1:], sizes))
    delayed = ((old_first - first) / (tail + Fraction(saving, k * m))
               if saving else Fraction(0))
    value = first + (old_first - first) * tail / (tail + Fraction(saving, k * m))
    return value, old_first, saving, delayed


def bayes(k, m, sizes, prices, weight):
    """Minimize total weighted cost over all adaptive batch choices."""
    old = (1 << k) - 1
    prior = [(old ^ (1 << i) ^ (1 << j), sum(prices[1:]))
             for i in range(k) for j in range(k, k + m)]
    if weight:
        prior.append((old, weight))

    @cache
    def solve(stage, unseen, cases):
        if not cases[0][0]:
            return 0
        length = sizes[stage] - (k + m - len(unseen))
        costs = []
        for batch in combinations(unseen, length):
            bought = sum(batch)
            rest = tuple(bit for bit in unseen if not bought & bit)
            branches = {}
            for errors, mass in cases:
                hits = errors & bought
                branches.setdefault(hits, []).append((errors ^ hits, mass))
            costs.append(sum(solve(stage + 1, rest, tuple(group))
                             for group in branches.values()))
        return prices[stage] * sum(w for _, w in cases) + min(costs)

    bits = tuple(1 << i for i in range(k + m))
    total = solve(0, bits, tuple(prior))
    solve.cache_clear()
    return Fraction(total, sum(w for _, w in prior))


def bill(k, sizes, prices, errors, delay):
    """Run the proposed branch on one realization of both group shuffles."""
    if not delay:
        order = list(range(sizes[-1]))
    else:
        order = [i for i in range(sizes[-1]) if i != k - 1]
        correction = any(i not in errors for i in range(k - 1))
        order.insert(sizes[0] if correction else len(order), k - 1)
    for i, end in enumerate(sizes):
        if len(errors.intersection(order[:end])) >= k:
            return sum(prices[:i + 1])
    raise AssertionError("Missing certificate")


def cost_by_placement(k, m, sizes, prices, delayed):
    """All binary orders for each correction count and outside error count."""
    for a in (0, 1):
        for b in range(a, m + 1):
            costs = []
            for old in combinations(range(k), k - a):
                for new in combinations(range(k, k + m), b):
                    errors = set(old + new)
                    before = bill(k, sizes, prices, errors, False)
                    after = bill(k, sizes, prices, errors, True)
                    costs.append(before + delayed * (after - before))
            yield a, b, sum(costs) / len(costs)


def best_fixed(k, m, sizes, prices):
    """Least average cost for a fixed order under uniform one-swap failures."""
    values = []
    for old in combinations(range(k + m), k):
        total = 0
        for drop in old:
            for extra in set(range(k + m)).difference(old):
                last = max((set(old) - {drop}) | {extra})
                total += prices[0] + sum(b for t, b in zip(sizes, prices[1:]) if last >= t)
        values.append(Fraction(total, k * m))
    return min(values)


class BatchedRepairTest(unittest.TestCase):
    def test_small_partitions(self):
        for n in range(2, 7):
            for k in range(1, n):
                m = n - k
                for count in range(1, m + 1):
                    for interior in combinations(range(k, n), count):
                        sizes = interior + (n,)
                        length = tuple(b - a for a, b in zip((0,) + interior, sizes))
                        for prices in (length, (1,) * len(sizes), (4, 2, 9, 1, 3, 8)[:len(sizes)]):
                            args = k, m, sizes, prices
                            value, fixed, weight, delayed = theorem(*args)
                            self.assertTrue(0 <= delayed <= 1, args)
                            self.assertEqual(bayes(*args, weight), value, args)
                            for a, b, actual in cost_by_placement(*args, delayed):
                                self.assertLessEqual(actual, value, (args, a, b))
                                if a == b and (weight or a):
                                    self.assertEqual(actual, value, (args, a))
                            if k >= 2 and sizes[0] > k:
                                self.assertEqual(best_fixed(*args), fixed, args)

    def test_spacing_changes_advantage(self):
        self.assertEqual(theorem(2, 4, (3, 4, 6), (3, 1, 2))[:2],
                         (Fraction(60, 13), Fraction(19, 4)))
        self.assertEqual(theorem(2, 4, (4, 5, 6), (4, 1, 1))[:2],
                         (Fraction(19, 4), Fraction(19, 4)))


if __name__ == "__main__":
    unittest.main()
