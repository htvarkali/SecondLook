"""Synthetic exact-price checks against the all-schedules boundary calculation."""

import unittest
from fractions import Fraction

import numpy as np
import price_map
from priced_check import status


class PricedTests(unittest.TestCase):
    def test_all_classes_and_inclusive_limits(self):
        bits = np.zeros((16, 17), dtype=bool)
        self.assertEqual(status(bits.tolist(), 1, 1), "no_hit")
        bits[0, 14] = bits[1, 15] = bits[2, 15] = bits[3, 16] = bits[4, 16] = True
        scale = 10**25
        for a, v, label in [(15, 1, "first_only"), (7, 1, "immediate"), (5, 131, "outside")]:
            self.assertEqual(status(bits, a * scale, v * scale), label)
        self.assertEqual(status(bits, 5 * scale, 131 * scale + 1), "suboptimal")
        bits[:] = False
        bits[0, 0] = bits[1, 16] = True
        self.assertEqual(status(bits, 1, scale), "first_only")

    def test_seeded_against_exhaustive_price_limits(self):
        rng = np.random.default_rng(731046)
        for _ in range(100):
            density = rng.choice([0.02, 0.12, 0.5, 0.9])
            bits = rng.random((16, 17)) < density
            info = price_map.limits(bits)
            prices = {Fraction(int(rng.integers(1, 32)), int(rng.integers(1, 32)))}
            for name in ("first", "next", "full"):
                if info and info[name]:
                    num, den = info[name]
                    prices.update([Fraction(num, den), Fraction(100 * num + 1, 100 * den)])
            for price in prices:
                self.assertEqual(
                    status(bits.tolist(), price.denominator, price.numerator),
                    price_map.status(info, price),
                )

    def test_bad_inputs(self):
        bits = np.zeros((16, 17), dtype=bool)
        for bad in [bits[:-1], bits[:, 1:], bits.astype(int), []]:
            with self.assertRaises(ValueError):
                status(bad, 1, 1)
        for a, v in [(0, 1), (1, -1), (True, 1), (1, 2.5)]:
            with self.assertRaises(ValueError):
                status(bits, a, v)
