"""Synthetic-only tests of CPU replay, renewal costs and block resampling."""
from itertools import product
import json
import unittest
from unittest.mock import patch

import numpy as np

import analyze_wave as analysis
from decisions import fit

CELL = analysis.CELLS[0]


def sample(n, control=False):
    group = np.arange(n) % 2
    cheap = np.full((n, 24), .5)
    extra = np.repeat(group[:, None], 4, axis=1)
    rich = np.column_stack((cheap, extra * int(not control)))
    return np.where(group, 80, 15), cheap, rich


def synthetic_records(hits):
    output = []
    for i, hit in enumerate(hits):
        alive = hit is None or hit > 10
        output.append(dict(cell=CELL, method="Record", device="cpu", seed=i, hit=hit,
                           cheap=[.5]*24 if alive else [], extra=[i % 2]*4 if alive else [],
                           control=[0]*4 if alive else [],
                           secondary=(.4 if i % 2 else .9) if hit is not None else None))
    return output


def fake_timings():
    rows = []
    for i in range(21):
        for j, name in enumerate(analysis.METHODS):
            seconds = [.6, 1., 1.4][i//7] if name == "TimeRich" else 1.
            rows.append(dict(cell=CELL, wave=0, index=i, seed=i+20, method=name,
                             position=(i+j) % 7, seconds=seconds, solved=1, warning=0, accepted=1,
                             measured=0, target=.8, device="mps", early=0, prefix_match=1))
    return rows


class RenewalTests(unittest.TestCase):
    def test_exact_budget_including_fees_and_zero_time_success(self):
        probability = analysis.solve_probability
        self.assertEqual(probability([19, 14], [1, 0], budget=18), 0.)
        self.assertEqual(probability([19, 14], [1, 0], budget=19), .5)
        self.assertEqual(probability([19, 14], [1, 0], budget=32), .5)
        self.assertEqual(probability([19, 14], [1, 0], budget=33), .75)
        self.assertEqual(probability([0, 5], [1, 0], budget=0), .5)
        self.assertEqual(probability([0, 5], [1, 0], budget=10), .875)
        self.assertEqual(probability([6, 14], [0, 0]), 0.)
        with self.assertRaises(ValueError):
            probability([0], [0])

    def test_renewal_matches_explicit_tree(self):
        def enumerate_attempts(remaining):
            if remaining < 0:
                return 0.
            return ((remaining >= 8) + enumerate_attempts(remaining-5)
                    + enumerate_attempts(remaining-7)) / 3
        self.assertAlmostEqual(analysis.solve_probability([8, 5, 7], [1, 0, 0], 34),
                               enumerate_attempts(34))


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def train(control):
            return fit(sample(120, control), sample(60, control), t=10, deadline=80,
                       cutoffs=range(15, 81, 5), h=4, trees=24)
        cls.policies = (train(False), train(True))

    def run_mock(self, hits, split="test", seed=0):
        with patch.object(analysis, "DRAWS", 600):
            result = analysis.analyze(CELL, split, synthetic_records(hits), *self.policies, seed)
        json.dumps(result, allow_nan=False)
        return result

    def test_selected_secondary_and_foregone(self):
        out = self.run_mock([15, 80]*32)
        summaries = {r["method"]: r for r in out["summary"]}
        self.assertEqual(set(summaries), set(analysis.METHODS))
        rich = summaries["TimeRich"]
        self.assertEqual((rich["solves"], rich["warnings"], rich["foregone"]), (32, 32, 32))
        self.assertEqual((rich["spend"], rich["cost"]), (1056, 33))
        self.assertAlmostEqual(rich["secondary"], .9)
        self.assertEqual(summaries["TimeControl"]["foregone"], 0)
        self.assertEqual(len(out["decisions"]), 7*64)
        self.assertEqual(out["fallback"][0]["mc_seed"], 96100)
        self.assertEqual(len(out["contrasts"]), 4)
        fixed = next(r for r in out["contrasts"] if r["reference"] == "Fixed")
        self.assertAlmostEqual(fixed["pct"], 10)
        self.assertEqual(fixed["qualifying_cell"], 0)
        self.assertGreater(fixed["mde_pct"], 0)
        self.assertEqual(fixed["valid_boot"], 600)

    def test_shift_all_miss_is_undefined(self):
        out = self.run_mock([None]*12, split="shift")
        self.assertTrue(all(r["cost"] is None and r["secondary"] is None for r in out["summary"]))
        self.assertTrue(all(r["p_solve_160"] == 0. for r in out["summary"]))
        self.assertAlmostEqual(out["summary"][0]["zero_hit_upper95"], 1-.05**(1/12))
        self.assertEqual(out["fallback"][0]["mc_seed"], 96101)
        self.assertIsNone(out["fallback"][0]["mix_vs_timeout_ratio"])
        self.assertTrue(all(r["pct"] is None and r["n_boot"] == 0 for r in out["contrasts"]))

    def test_no_reached_features_and_seed_sensitivity(self):
        out = self.run_mock([0, 10]*5)
        for r in out["summary"]:
            self.assertEqual((r["solves"], r["warnings"], r["cost"]), (10, 0, 5))
        for seed in (1, 2):
            sensitivity = self.run_mock([0, 10]*5, seed=seed)
            self.assertEqual(set(sensitivity), {"summary"})
            self.assertTrue(all(r["forest_seed"] == seed for r in sensitivity["summary"]))

    def test_duplicate_input_seed_is_rejected(self):
        rows = synthetic_records([15, 80])
        rows[1]["seed"] = 0
        with self.assertRaises(ValueError):
            analysis.analyze(CELL, "test", rows, *self.policies)


class BlockTests(unittest.TestCase):
    def test_exact_three_block_distribution(self):
        out = analysis.gpu_analysis(fake_timings())
        self.assertEqual(len(out["gpu_summary"]), 7)
        self.assertEqual(len(out["gpu_contrasts"]), 6)
        exact = [100 * (sum(costs)/3 - 1) for costs in product([.6, 1., 1.4], repeat=3)]
        for row in out["gpu_contrasts"]:
            self.assertAlmostEqual(row["pct"], 0)
            self.assertEqual(row["valid_boot"], 27)
            np.testing.assert_allclose([row["low"], row["high"]], np.percentile(exact, [2.5, 97.5]))
        json.dumps(out, allow_nan=False)

    def test_zero_solve_block_withholds_only_affected_interval(self):
        rows = fake_timings()
        for row in rows:
            if row["index"] < 7 and row["method"] == "Fixed":
                row["solved"] = 0
        contrasts = analysis.gpu_analysis(rows)["gpu_contrasts"]
        fixed = next(r for r in contrasts if r["reference"] == "Fixed")
        self.assertEqual((fixed["low"], fixed["high"], fixed["valid_boot"]), (None, None, 26))
        self.assertEqual(sum(r["low"] is None for r in contrasts), 1)

    def test_incomplete_or_unbalanced_timing_raises(self):
        rows = fake_timings()
        with self.assertRaises(ValueError):
            analysis.gpu_analysis(rows[1:])
        rows[0]["position"] = 2
        with self.assertRaises(ValueError):
            analysis.gpu_analysis(rows)


if __name__ == "__main__":
    unittest.main()
