"""Small exact checks for the affine break-even certificate. Run in this folder."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import comb
import unittest

import affine
import certify as c


def ordered_values(total, bar, counts, lengths, price, multipliers):
    """Independent exact recursion on the full binary tree.

    Compute unnormalized net score (one actual charge per visited look) and
    normalize only at the end. Each first length has its own risk penalty.
    """
    r = F(price, c.Q)

    def probability(prefix, k):
        if not 0 <= k - sum(prefix) <= total - len(prefix):
            return F(0)
        return F(comb(total - len(prefix), k - sum(prefix)), comb(total, k))

    def fixed(first, multiplier):
        penalty = F(multiplier, c.M) * (1 + r)

        @lru_cache(None)
        def continuation(prefix):
            n = len(prefix)
            full = sum(probability(prefix, k) for k in counts) / len(counts)
            failure = sum((probability(prefix, k) for k in counts if k < bar),
                          F(0)) / len(counts)
            stop = (1 - F(n, total) + r) * failure - penalty * probability(prefix, bar)
            best = max(F(0), stop)
            for m in lengths:
                if m > n:
                    value = sum(continuation(prefix + extension)
                                for extension in product((0, 1), repeat=m - n))
                    best = max(best, value - full * r)
            return best

        value = sum(continuation(prefix) for prefix in product((0, 1), repeat=first))
        return (value - r + penalty / 100) / (1 + r)

    return [fixed(n, lam) for n, lam in zip(lengths, multipliers)]


class Affine(unittest.TestCase):
    def test_affine_optimum_chooses_another_length(self):
        # Failure has one correct answer. At 8/9 seen, one unseen correct
        # answer is a free rejection. Randomization is needed at 7/9 seen.
        rows = c.mixtures(9, 2, [1], (7, 8))
        floor, n, cutoff, num, den, s = affine.baseline(9, rows)
        self.assertEqual(c.baseline(9, rows)[1], 7)
        self.assertEqual(n, 8)
        self.assertEqual(cutoff, 1)
        self.assertLessEqual(F(num, den) * F(2, 9), F(1, 100))
        prob = F(1, 9) + F(8, 9) * F(num, den)
        self.assertLessEqual(F(s, c.Q), prob)
        self.assertLessEqual(F(floor, c.Q), F(1, 9) * prob / (1 - prob))

    def test_large_charge_and_zero_multiplier(self):
        rows = c.mixtures(8, 3, [0, 0, 0, 0, 8], (6, 7))
        # Exactly 4/5 are rejected at no risk. C1 = (1/4)(4/5)/(1/5).
        self.assertEqual(affine.baseline(8, rows)[0], c.Q)
        record = affine.certify_factor(8, rows)
        self.assertEqual(record["factor_milli"], 1011)
        self.assertGreater(record["normalized_slack"], 0)
        self.assertEqual(record, affine.certify_factor(8, rows, record))

    def test_ordered_prefix_values(self):
        lengths = (1, 3, 5, 6)
        multipliers = [100 * c.M, 0, 555555, 2848484]
        for counts in ([0, 2, 3, 3, 4, 7], [1, 3, 4, 6]):
            rows = c.mixtures(7, 4, counts, lengths)
            for price in (0, 12781141, 2 * c.Q, 10**30):
                exact = ordered_values(7, 4, counts, lengths, price, multipliers)
                bounds = affine.upper_by_start(7, rows, price, multipliers)
                for value, upper in zip(exact, bounds):
                    self.assertLessEqual(value * c.Q, upper)
                    self.assertLess(upper - value * c.Q, 1000)

    def test_nontrivial_multiplier_and_invalid_witness(self):
        rows = c.mixtures(8, 4, [3, 4, 5, 6], (3,))
        record = affine.certify_factor(8, rows)
        self.assertGreater(record["multipliers"][0], 0)
        self.assertEqual(record, affine.certify_factor(8, rows, record))
        with self.assertRaises(ArithmeticError):
            affine.certify_factor(8, rows, dict(record, multipliers=[0]))
        with self.assertRaises(ValueError):
            affine.upper_by_start(8, rows, 1, [-1])
        with self.assertRaises(ArithmeticError):
            affine.baseline(8, c.mixtures(8, 4, [0], (7,)))


if __name__ == "__main__":
    unittest.main()
