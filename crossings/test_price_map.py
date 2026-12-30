"""Small cases for exact target and price regions."""

import unittest
from fractions import Fraction

import numpy as np
from price_map import common, limits, ranges, status, sweep


class PriceTests(unittest.TestCase):
    def test_interior_tie_and_horizon(self):
        z = np.zeros((16, 17), dtype=bool)
        self.assertIsNone(limits(z))
        z[0, 16] = True
        info = limits(z)
        self.assertIsNone(info["first"])
        self.assertIsNone(info["full"])
        self.assertEqual(status(info, 10**9), "first_only")
        self.assertFalse(common(info, info))

    def test_analytic_example(self):
        z = np.zeros((16, 17), dtype=bool)
        z[0, 14] = z[1, 15] = z[2, 15] = z[3, 16] = z[4, 16] = True
        bounds = limits(z)
        self.assertEqual(bounds["support"], [0, 14, 15, 16])
        self.assertEqual(bounds["first"], [1, 15])
        self.assertEqual(bounds["next"], [1, 7])
        self.assertEqual(bounds["full"], [131, 5])
        self.assertEqual(status(bounds, Fraction(1, 15)), "first_only")
        self.assertEqual(status(bounds, Fraction(1, 7)), "immediate")
        self.assertEqual(status(bounds, Fraction(131, 5)), "outside")
        self.assertEqual(status(bounds, 27), "suboptimal")
        self.assertTrue(common(bounds, bounds))
        self.assertFalse(common(bounds, dict(bounds, next=[131, 5], full=None)))
        self.assertFalse(common(None, bounds))

    def test_intervals_and_exact_endpoints(self):
        row = dict(
            a_hits=[0] * 16 + [123], b_hits=[0] * 16 + [125], update_ns=[10] * 16, a_ns=[2] * 17
        )
        records = list(sweep(("cifar10", "plain"), [row] * 16))
        self.assertEqual(
            [(x["start"], x["end"]) for x in records], [(1, 123), (124, 125), (126, 1000)]
        )
        self.assertEqual(ranges(records, lambda x: x["a"] is None), "124–1000")
        self.assertEqual(ranges(records, lambda x: x["b"] is None), "126–1000")
        self.assertEqual(ranges(records, lambda x: x["common"]), "—")

    def test_initial_hit_does_not_divide_by_zero(self):
        z = np.zeros((16, 17), dtype=bool)
        z[:, 0] = True
        info = limits(z)
        self.assertEqual(status(info, 0), "first_only")
        self.assertEqual(info["detections"], 16)
        self.assertIsNone(info["full"])

    def test_bad_input(self):
        for x in ([], [[True] * 16], [[0] * 17]):
            with self.assertRaises(ValueError):
                limits(x)
