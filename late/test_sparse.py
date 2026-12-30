"""Synthetic tests only. Do not open the probe before paired approval."""

import unittest
from sparse import prices, choose, development, profile


class SparseTest(unittest.TestCase):
    def test_selection(self):
        s = {
            "tail": ((0, 0, 0), (0, 0, 0)),
            "one": ((100, 2, 0), (1, 1, 0)),
            "two": ((90, 3, 0), (150, 2, 0)),
        }
        picked, dev, test, win = choose(s, 1, 2)
        self.assertEqual(picked, "one")
        self.assertEqual(test["two"], 146)
        self.assertFalse(win)
        self.assertEqual(choose(s, 1, 50)[0], "tail")

    def test_cost(self):
        rows = [
            dict(classes=100, arm="packed_" + arm, round=i, ns=value, bits_sha256="same")
            for i in range(32)
            for arm, value in [("single", 100), ("many", 300)]
        ]
        self.assertEqual(prices(100, rows), 20)
        with self.assertRaises(ValueError):
            prices(100, rows[:-1])

    def test_scope(self):
        p = dict(start=20, target=10, below_checks=2)
        history = [dict(task="x", counts=[20, 2, 7, 10, 1])]
        self.assertEqual(development("x", p, history), [2, 7, 10])
        rule = dict(grid=[512], safe=[10], other=[10], ticks=1, other_ticks=0)
        gain, looks, miss = profile([0, 10], 10, rule)
        self.assertAlmostEqual(gain, 5488)
        self.assertAlmostEqual(looks, 2)
        self.assertAlmostEqual(miss, 1)
