"""Exact, small-instance checks for certificate repair with two probe prices."""

from fractions import Fraction
from functools import cache
from itertools import combinations
from math import comb
import unittest


def mixture(k, m, d, old, outside):
    """Return the minimax cost and probabilities of the exterior quotas."""
    weights = [comb(k, a) * comb(m, a) * Fraction(outside, old) ** a
               for a in range(d + 1)]
    means = [Fraction(a * (m + 1), a + 1) for a in range(d + 1)]
    mu = sum(w * c for w, c in zip(weights, means)) / sum(weights)
    tails = [Fraction(1)]
    total = Fraction(0)
    for j in range(1, d + 1):
        total += weights[j - 1] * (mu - means[j - 1])
        saved = Fraction(old * j, k - j + 1)
        tails.append(outside * total / (weights[j] * saved))
    tails.append(Fraction(0))
    return old * k + outside * mu, [a - b for a, b in zip(tails, tails[1:])]


def best_adaptive_average(k, m, d, old, outside):
    """Optimize prior-weighted cost over all observation-dependent query trees."""
    prices = [old] * k + [outside] * m
    labels = tuple(1 << i for i in range(k + m))
    prior = []
    for mask in range(1 << (k + m)):
        a = bin(mask >> k).count("1")
        if bin(mask).count("1") == k and a <= d:
            prior.append((mask, old ** (k - a) * outside ** a))

    @cache
    def bill(unseen, cases):
        if not cases or not cases[0][0]:
            return 0
        mass = sum(w for _, w in cases)
        candidates = []
        for bit in unseen:
            remaining = tuple(item for item in unseen if item != bit)
            miss = tuple((mask, w) for mask, w in cases if not mask & bit)
            hit = tuple((mask ^ bit, w) for mask, w in cases if mask & bit)
            candidates.append(mass * prices[bit.bit_length() - 1]
                              + bill(remaining, miss) + bill(remaining, hit))
        return min(candidates)

    result = Fraction(bill(labels, tuple(prior)), sum(w for _, w in prior))
    bill.cache_clear()
    return result


def quota_bill(k, m, inside_bits, outside_bits, quota, old, outside):
    """Simulate actual probes, stopping only when k errors have been seen."""
    needed = k
    spent = 0
    split = 0
    for i in range(m):
        if not quota:
            break
        spent += outside
        split += 1
        if i in outside_bits:
            quota -= 1
            needed -= 1
            if not needed:
                return spent
    for i in range(k):
        spent += old
        if i in inside_bits:
            needed -= 1
            if not needed:
                return spent
    for i in range(split, m):
        spent += outside
        if i in outside_bits:
            needed -= 1
            if not needed:
                return spent
    raise AssertionError("placement did not contain a full certificate")


def expected_bill(k, m, a, b, old, outside, probabilities):
    """Enumerate the uniform binary orders for a corrections and b new errors."""
    by_quota = [0] * len(probabilities)
    for interior in combinations(range(k), k - a):
        for exterior in combinations(range(m), b):
            for j in range(len(probabilities)):
                by_quota[j] += quota_bill(k, m, interior, exterior, j, old, outside)
    total = sum(p * cost for p, cost in zip(probabilities, by_quota))
    return total / (comb(k, a) * comb(m, b))


class WeightedRepairTest(unittest.TestCase):
    def test_all_small_games(self):
        for n in range(1, 7):
            for k in range(1, n + 1):
                m = n - k
                for d in range(min(k, m) + 1):
                    for old, outside in ((1, 1), (3, 1), (1, 3), (5, 7), (7, 5)):
                        args = k, m, d, old, outside
                        value, probs = mixture(*args)
                        self.assertEqual(sum(probs), 1, args)
                        self.assertGreaterEqual(min(probs), 0, args)
                        self.assertEqual(best_adaptive_average(*args), value, args)
                        for a in range(d + 1):
                            for b in range(a, m + 1):
                                cost = expected_bill(k, m, a, b, old, outside, probs)
                                self.assertLessEqual(cost, value, (args, a, b))
                                if a == b:
                                    self.assertEqual(cost, value, (args, a))

    def test_expensive_outside_counterexample(self):
        value, probs = mixture(2, 2, 2, 1, 3)
        self.assertEqual(value, Fraction(76, 11))
        self.assertEqual(probs, [Fraction(i, 11) for i in (2, 3, 6)])
        self.assertLess(value, 1 + 2 * 3)

    def test_sharp_old_first_bound(self):
        for k in range(1,14):
            for m in range(14):
                for d in range(min(k,m)+1):
                    for a,b in ((1,1),(2,7),(7,2),(1,1000),(1000,1)):
                        value,_ = mixture(k,m,d,a,b)
                        gap = k*a + Fraction(b*d*(m+1),d+1) - value
                        bound = Fraction(d*max(a,b),k+1)
                        self.assertLessEqual(0,gap)
                        self.assertLessEqual(gap,bound)
                        self.assertLess(bound,max(a,b))
                        if a==b and d==min(k,m):
                            self.assertEqual(gap,bound)

    def test_extreme_price_ratios_and_large_groups(self):
        for k, m in ((1, 100), (50, 50), (21, 126), (199, 36)):
            for old, outside in ((1, 1000), (1, 1), (1000, 1)):
                for d in (0, 1, min(k, m) // 2, min(k, m)):
                    value, probs = mixture(k, m, d, old, outside)
                    self.assertEqual(sum(probs), 1)
                    self.assertGreaterEqual(min(probs), 0)
                    self.assertLessEqual(value, k * old + m * outside)
                    if not d:
                        self.assertEqual(value, k * old)
                    if old == outside and d == min(k, m):
                        self.assertEqual(value, Fraction(k * (k + m + 1), k + 1))


if __name__ == "__main__":
    unittest.main()
