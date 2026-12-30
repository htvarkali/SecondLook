"""Independent synthetic replay checks. No fitted models or trajectories."""

import json
import unittest
from fractions import Fraction

import numpy as np

from schedules import _totals, analyze, analyze_many, boundaries


def row(*times):
    return [t in times for t in range(17)]


def direct(bits, mask):
    visits = [0] + [t for t in range(1, 16) if mask & (1 << (t - 1))] + [16]
    updates = checks = solves = 0
    for path in bits:
        for t in visits:
            checks += 1
            if path[t]:
                solves += 1
                break
        updates += t
    return updates, checks, solves


def best(table, choices, a, v):
    return min(
        (Fraction(a * u + v * c, s), mask) for mask in choices for u, c, s in [table[mask]] if s
    )[1]


def limit(table, ref):
    u0, c0, s0 = table[ref]
    pairs = [
        (Fraction(u * s0 - u0 * s, c0 * s - c * s0), mask)
        for mask, (u, c, s) in enumerate(table)
        if c0 * s > c * s0
    ]
    if not pairs:
        return None, None
    ratio, mask = min(pairs)
    return [ratio.numerator, ratio.denominator], mask


class ScheduleTests(unittest.TestCase):
    def test_independent_full_enumeration(self):
        bits = [
            row(0),
            row(),
            row(16),
            row(1, 4, 7, 12),
            row(2, 3, 5, 15),
            row(1, 3, 8, 13, 16),
            row(5, 6, 9, 10, 15),
            row(14),
        ]
        persistent = [[any(x[: t + 1]) for t in range(17)] for x in bits]
        ref = sum(1 << (t - 1) for t in (1, 2, 5, 14))
        masks = range(32768)
        limits = boundaries(bits)
        tables = {}
        for key, inputs in [("actual", bits), ("persistent", persistent)]:
            table = tables[key] = [direct(inputs, m) for m in masks]
            np.testing.assert_array_equal(_totals(np.array(inputs)), np.array(table).T)
            self.assertEqual((limits[key], limits[key + "_mask"]), limit(table, ref))

        prices = [(1, 1), (45, 7), (1, 20)]
        results = analyze_many(bits, prices)
        json.dumps(results, allow_nan=False)
        for (a, v), result in zip(prices, results):
            table = tables["actual"]
            self.assertEqual(result["reference"]["mask"], ref)
            self.assertEqual(result["winner"]["mask"], best(table, masks, a, v))
            target = best(tables["persistent"], masks, a, v)
            self.assertEqual(result["persistent"]["mask"], target)
            self.assertEqual(result["imputed"]["mask"], target)
            self.assertEqual(result["persistent"]["solves"], table[target][2])
            self.assertEqual(result["imputed"]["solves"], tables["persistent"][target][2])
            periodic = {sum(1 << (t - 1) for t in range(d, 16, d)) for d in range(1, 17)}
            self.assertEqual(result["periodic"]["mask"], best(table, periodic, a, v))
            sub = [m for m in masks if m | ref == ref]
            one = [m for m in sub if (m ^ ref).bit_count() == 1]
            self.assertEqual(result["best_subset"]["mask"], best(table, sub, a, v))
            self.assertEqual(result["single"]["mask"], best(table, one, a, v))
            self.assertEqual(result["four"]["steps"], [0, 4, 8, 12, 16])

    def test_persistent_ties_change_true_cost(self):
        result = analyze([row(15), row(16)], 1, 1)
        self.assertEqual(result["persistent_ties"], 2)
        self.assertEqual(result["persistent"]["mask"], 0)
        self.assertEqual(result["persistent"]["regret"], 1)
        self.assertEqual(result["persistent_oracle"], result["winner"])
        self.assertEqual(analyze([row(0)], 1, 2)["persistent_ties"], 32768)
        self.assertIsNone(analyze([row()], 1, 1)["persistent_ties"])
        lost = analyze([row(1), row()], 1, 30)
        self.assertEqual(lost["persistent_oracle"]["solves"], 0)

    def test_joint_deletion_and_exact_ties(self):
        bits = [row(14, 16), row(15, 16)]
        self.assertEqual(
            boundaries(bits),
            {
                "actual": [3, 1],
                "actual_mask": 0,
                "persistent": [1, 1],
                "persistent_mask": 1 << 14,
            },
        )
        huge = 10**25
        near, tie, over, high = analyze_many(
            bits, [(huge, 3 * huge - 1), (1, 3), (huge, 3 * huge + 1), (1, 4)]
        )
        self.assertEqual(near["winner"]["mask"], near["reference"]["mask"])
        self.assertTrue(tie["support_optimal"])
        self.assertEqual(tie["winner"]["mask"], 0)
        self.assertEqual(tie["immediate_count"], 1)
        self.assertFalse(over["support_optimal"])
        self.assertGreater(over["reference"]["regret"], 0)
        self.assertFalse(high["single_improves"])
        self.assertTrue(high["joint_deletion"])
        self.assertTrue(high["nonlocal"])
        self.assertFalse(high["immediate_certified"])
        self.assertEqual(high["persistent"]["regret"], 3 / 48)

    def test_insertion_beats_every_subset(self):
        result = analyze([row(12, 14, 15, 16), row(13, 14, 15, 16)], 2, 7)
        self.assertEqual(result["winner"]["steps"], [0, 14, 16])
        self.assertTrue(result["nonlocal"])
        self.assertFalse(result["joint_deletion"])

    def test_zero_detections_and_unbounded(self):
        bits = [row(1), row()]
        result = analyze(bits, 1, 30)
        self.assertEqual(result["persistent"]["solves"], 0)
        self.assertEqual(result["persistent"]["lost"], 1)
        self.assertFalse(result["persistent_optimal"])
        self.assertIsNone(result["single"]["cost"])
        self.assertIsNone(result["persistent"]["regret"])
        self.assertIsNone(boundaries(bits)["actual"])
        self.assertEqual(boundaries(bits)["persistent"], [15, 1])
        self.assertIsNone(boundaries([row()]))
        empty = analyze([row()], 1, 1)
        self.assertIsNone(empty["winner"])
        self.assertIsNone(empty["support_optimal"])
        self.assertIsNone(empty["immediate_certified"])
        self.assertEqual(empty["reference"]["work"], 18)
        immediate = analyze([row(0)], 1, 1)
        self.assertEqual(immediate["winner"]["mask"], 0)
        self.assertIsNone(immediate["single"])
        self.assertEqual(immediate["immediate_count"], 0)

    def test_wrong_inputs(self):
        for bad in ([], [row()[:-1]], [[1] * 17], [row(), []]):
            with self.assertRaises(ValueError):
                analyze(bad, 1, 1)
        for a, v in [(0, 1), (1, -1), (True, 1), (1, 3.5)]:
            with self.assertRaises(ValueError):
                analyze([row()], a, v)
