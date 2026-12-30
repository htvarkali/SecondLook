"""Synthetic checks for probabilities chosen before scoring."""
import json
import unittest

from frontiers.comparisons import evaluate, fit
from frontiers.comparisons.test_comparisons import samples
from frontiers.frozen_rate import controls, rate


class FrozenRateTests(unittest.TestCase):
    def setUp(self):
        self.tune = samples(100, [5, 10, 15, 60, None]*4)
        self.bundle = fit(samples(0, [20, 40, 75, None]*12), self.tune, trees=5)
        self.scores = evaluate(self.bundle, samples(200, [0, 10, 15, 80, None]))[0]

    def test_source_tuning_only(self):
        counts = rate(self.bundle, self.tune)
        self.assertEqual(counts[1], 12)
        self.assertEqual(counts[0], sum(rate(self.bundle, [r])[0] for r in self.tune))
        self.assertEqual(rate(self.bundle, self.tune[:2]), [0, 0])
        self.assertEqual(json.loads(json.dumps(counts)), counts)
        with self.assertRaises(ValueError):
            rate(self.bundle, [dict(self.tune[0], split="test")])

    def test_fixed_rate_endpoints(self):
        for counts, indexes in (([0, 0], (0, 0, 0)), ([3, 3], (1, 6, 4))):
            results = controls(self.scores, counts)
            self.assertEqual([r["method"] for r in results],
                             ["FrozenRandom", "FrozenRandomControl", "FrozenRandomWait"])
            for row, index in zip(results, indexes):
                self.assertEqual(tuple(row), tuple(self.scores[index]))
                self.assertEqual(row, dict(self.scores[index], method=row["method"]))
        with self.assertRaises(ValueError):
            controls(self.scores, [2, 1])

    def test_ratio_of_expected_totals(self):
        scores = [dict(r) for r in self.scores]
        scores[0].update(spend=120., solves=2., work=120., foregone=2.)
        scores[1].update(spend=160., solves=4., work=148., foregone=0.)
        first, _, wait = controls(scores, [1, 3])
        self.assertEqual(first["cost"], 50.)
        self.assertEqual(first["bought"], 1.)
        self.assertEqual(wait["routed"], 1.)
        self.assertEqual(wait["bought"], 0.)
        self.assertIsNone(wait["fee_tie_cheap"])
        self.assertAlmostEqual(first["fee_tie_cheap"], 4 + 80/3)
        self.assertAlmostEqual(first["vs_cheap_pct"], -100/6)
        json.dumps(first, allow_nan=False)

    def test_no_solves(self):
        scores = evaluate(self.bundle, samples(300, [None]))[0]
        for row in controls(scores, [1, 2]):
            self.assertIsNone(row["cost"])
            self.assertIsNone(row["fee_tie_cheap"])
            self.assertIsNone(row["vs_wait_pct"])
