"""Small exact checks of the repair experiment, independent of training data."""

from fractions import Fraction
from functools import cache
from itertools import permutations
from math import comb, factorial
import unittest


def repair(k, m, d):
    """Return the proposed value and probability of searching outside first."""
    weights = [comb(k, a) * comb(m, a) for a in range(d + 1)]
    means = [Fraction(a * (m + 1), a + 1) for a in range(d + 1)]
    extra = sum(w * c for w, c in zip(weights, means)) / sum(weights)
    coins = [Fraction(0)]
    for j in range(1, d + 1):
        tail = sum(weights[a] * (means[a] - extra) for a in range(j, d + 1))
        coins.append(k * tail / (j * weights[j]))
    return k + extra, [*coins, Fraction(0)]


def adaptive_lower_bound(n, k, prior):
    """For every budget, maximize completions over all adaptive decision trees.

    The state lists compatible error masks on unseen items. Multiplicity counts
    prior mass. An empty mask means all k errors have already been witnessed.
    """
    @cache
    def maximum(unseen, masks, budget):
        if not masks or not masks[0]:
            return len(masks)
        if not budget:
            return 0
        best = 0
        for bit in unseen:
            left = tuple(i for i in unseen if i != bit)
            miss = tuple(mask for mask in masks if not mask & bit)
            found = tuple(mask ^ bit for mask in masks if mask & bit)
            best = max(best, maximum(left, miss, budget - 1)
                       + maximum(left, found, budget - 1))
        return best

    initial = tuple(1 << i for i in range(n))
    tails = [len(prior)] * k
    for budget in range(k, n):
        tails.append(len(prior) - maximum(initial, prior, budget))
    maximum.cache_clear()
    return Fraction(sum(tails), len(prior))


def inspections(k, mask, order):
    for count, bit in enumerate(order, start=1):
        k -= bool(mask & bit)
        if not k:
            return count
    raise AssertionError("placement should be a failure")


def mean_cost(k, m, mask, coins):
    """Enumerate both shuffles and take exact expectation over the policy coin."""
    old = tuple(1 << i for i in range(k))
    outside = tuple(1 << i for i in range(k, k + m))
    total = Fraction(0)
    for order in permutations(old):
        prefix, last = order[:-1], order[-1:]
        corrections = sum(not mask & bit for bit in prefix)
        p = coins[corrections + 1]
        for tail in permutations(outside):
            a = inspections(k, mask, order + tail)
            b = inspections(k, mask, prefix + tail + last)
            total += a + p * (b - a)
    return total / (factorial(k) * factorial(m))


class RepairTest(unittest.TestCase):
    def test_adaptive_lower_bound_and_all_placements(self):
        for n in range(1, 7):
            for k in range(1, n + 1):
                m = n - k
                for d in range(min(k, m) + 1):
                    value, coins = repair(k, m, d)
                    allowed = tuple(mask for mask in range(1 << n)
                                    if mask.bit_count() >= k
                                    and k - (mask & ((1 << k) - 1)).bit_count() <= d)
                    prior = tuple(mask for mask in allowed if mask.bit_count() == k)
                    self.assertEqual(adaptive_lower_bound(n, k, prior), value, (n, k, d))
                    for mask in allowed:
                        cost = mean_cost(k, m, mask, coins)
                        self.assertLessEqual(cost, value, (n, k, d, mask))
                        if mask in prior:
                            self.assertEqual(cost, value, (n, k, d, mask))

    def test_probability_bounds_and_endpoints(self):
        for k in range(1, 15):
            for m in range(1, 15):
                for d in range(min(k, m) + 1):
                    value, coins = repair(k, m, d)
                    limit = Fraction(k, k + 1)
                    self.assertTrue(all(0 <= p <= limit for p in coins))
                    if d == 0:
                        self.assertEqual(value, k)
                    if d == 1:
                        self.assertEqual(value, k + Fraction((m + 1) * k * m, 2 * (k * m + 1)))
                    if d == min(k, m):
                        self.assertEqual(value, k + limit * m)
                        self.assertEqual(coins[1:-1], [limit] * d)


if __name__ == "__main__":
    unittest.main()
