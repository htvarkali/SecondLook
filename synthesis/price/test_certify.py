"""Small independent checks for the integer verifier. Run from this folder."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
from math import comb
import unittest

import certify as c


def mass(total, ones, seen, x):
    """Count samples instead of subsets of marked positions."""
    if x > seen:
        return F(0)
    return F(comb(ones, x) * comb(total - ones, seen - x), comb(total, seen))


def exhaustive_net(total, bar, counts, lengths, price, multiplier):
    """Solve the relaxed problem on entire ordered bit strings, exactly.

    At each prefix enumerate all extensions to every possible next look,
    retaining the complete history. No bridge identities or count reduction.
    """
    @lru_cache(None)
    def value(prefix):
        n = len(prefix)
        full, failure, null = F(0), F(0), F(0)
        for suffix in product((0, 1), repeat=total - n):
            k = sum(prefix + suffix)
            weight = F(counts.count(k), len(counts) * comb(total, k))
            full += weight
            if k < bar:
                failure += weight
            if k == bar:
                null += F(1, comb(total, bar))
        if n:
            best = max(F(0), F(total - n, total) * failure - multiplier * null)
        else:
            best = -price  # first look required
        for m in lengths:
            if m > n:
                later = sum(value(prefix + s) for s in product((0, 1), repeat=m - n))
                best = max(best, later - price * full)
        return best

    return value(()) + multiplier * F(c.CAP, c.Q)


class Certificates(unittest.TestCase):
    def test_masses_and_rounding(self):
        for total in range(1, 10):
            for ones in range(total + 1):
                for seen in range(total + 1):
                    lo, hi = c.pmf(total, ones, seen, total + 1)
                    for x in range(total + 1):
                        p = mass(total, ones, seen, x) * c.Q
                        self.assertEqual(int(lo[x]), p // 1)
                        self.assertEqual(int(hi[x]), -((-p) // 1))

    def test_lower_bound_and_risk(self):
        total, bar = 8, 5
        counts = [0, 2, 3, 3, 4, 6, 8]
        for seen in range(1, total):
            rows = c.mixtures(total, bar, counts, (seen,))
            floor, n, boundary, num, den = c.baseline(total, rows)
            self.assertEqual(n, seen)

            def rejection(k):
                return (sum(mass(total, k, n, x) for x in range(boundary))
                        + F(num, den) * mass(total, k, n, boundary))

            for k in range(bar, total + 1):
                self.assertLessEqual(rejection(k), F(1, 100))
            earned = F(total - n, total * len(counts)) * sum(
                rejection(k) for k in counts if k < bar)
            self.assertLessEqual(F(floor, c.Q), earned)
            self.assertLess(earned * c.Q - floor, 2 * bar + 3)

    def test_ordered_tree_upper_bound(self):
        total, bar, lengths = 7, 4, (1, 3, 5, 6)
        for counts in ([0, 1, 3, 3, 4, 7], [2, 3], [1, 4, 4, 6]):
            rows = c.mixtures(total, bar, counts, lengths)
            for price, multiplier in ((0, 0), (11230001, 777777),
                                      (79999999, 3333333), (900000000, 100 * c.M)):
                exact = exhaustive_net(total, bar, counts, lengths,
                                       F(price, c.Q), F(multiplier, c.M))
                upper = c.upper_net(total, rows, price, multiplier)
                self.assertLessEqual(exact * c.Q, upper)
                self.assertLess(upper - exact * c.Q, 1000)

    def test_witness_units(self):
        rows = json.loads(c.WITNESS.read_text())
        self.assertEqual(len(rows), 12)
        for row in rows.values():
            self.assertGreater(row["floor"], 0)
            self.assertEqual(row["price"], 1011 * row["floor"] // 1000)
            self.assertGreater(row["slack"], 0)
            self.assertIn(row["length"], c.LENGTHS)
            self.assertTrue(0 <= row["numerator"] < row["denominator"])


if __name__ == "__main__":
    unittest.main()
