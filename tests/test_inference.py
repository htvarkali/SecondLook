"""Synthetic checks of cost accounting, survivor AUC and paired resampling."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from inference import summarize
sys.path.pop(0)

MISS = 10**9
DEADLINE = 2000


def rule(hits, step=100, warn=(), fee=0):
    measured = hits > step
    warning = np.isin(np.arange(len(hits)), warn) & measured
    surcharge = fee * measured
    return dict(cost=np.where(warning, step, np.minimum(hits, DEADLINE)) + surcharge,
                success=(hits <= DEADLINE) & ~warning, measured=measured, warning=warning,
                score=np.where(measured, warning.astype(float), 0.), surcharge=surcharge)


def example():
    hits = np.array([99, 100, 101, 1000, 2000, MISS])
    policies = dict(Timeout=rule(hits, step=MISS), Matched=rule(hits, warn=[5]),
                    Curvature=rule(hits, warn=[4, 5], fee=18), Late=rule(hits, step=1000))
    return hits, policies


class SummaryTests(unittest.TestCase):
    def test_first_hits_survivors_and_fixed_decision_pricing(self):
        hits, policies = example()
        policies["Curvature"]["score"] = np.array([1, 1, 0, 0, .8, .9])
        policies["Late"]["score"] = np.array([1, 1, 1, 1, .2, .8])
        policies["TransferCurvature"] = policies["Curvature"]
        policies["TransferMatched"] = policies["Timeout"]
        rows, contrasts = summarize("mock", 2, DEADLINE, hits, policies, 20, 19)
        by_method = {s["method"]: s for s in rows}
        c = by_method["Curvature"]
        self.assertEqual((c["failures"], c["solves"], c["warnings"], c["foregone"]), (1, 4, 2, 1))
        self.assertEqual((c["measured_rate"], c["success_rate"]), (4/6, 4/6))
        self.assertEqual((c["auc"], by_method["Late"]["auc"]), (1., 1.))
        self.assertIsNone(by_method["Timeout"]["auc"])
        self.assertEqual((c["cost"], c["free_cost"], c["measured_cost"]), (393., 375., 395.))
        self.assertEqual((c["break_even_timeout"], c["break_even_matched"]), (685., 305.))
        self.assertEqual(by_method["TransferCurvature"]["break_even_matched"], 685.)
        self.assertIsNone(by_method["Matched"]["measured_cost"])
        self.assertAlmostEqual(c["vs_timeout_pct"], 100 * (393/1060 - 1))
        self.assertTrue(all(r["low"] is None and r["high"] is None for r in contrasts))

    def test_price_does_not_retrain_or_reprice_other_methods(self):
        hits, policies = example()
        policies["Width"] = policies["Curvature"]
        policies["Tangent"] = rule(hits, fee=1800)
        rows, contrasts = summarize("mock", 1, DEADLINE, hits, policies, 0, 42, B=64)
        pricey, second = summarize("mock", 1, DEADLINE, hits, policies, 200, 42, B=64)
        self.assertEqual(contrasts, second)
        for before, after in zip(rows, pricey):
            if before["method"] == "Curvature":
                self.assertEqual(after.pop("measured_cost") - before.pop("measured_cost"), 200)
            self.assertEqual(before, after)

    def test_negative_break_even_is_retained(self):
        hits = np.array([110, 110])
        policies = dict(Timeout=rule(hits, step=MISS), Matched=rule(hits),
                        Curvature=rule(hits, warn=[1], fee=18))
        rows, _ = summarize("mock", 2, DEADLINE, hits, policies, 1, 19)
        self.assertEqual(rows[-1]["break_even_timeout"], -50.)

    def test_one_class_and_absent_diagnostics(self):
        hits = np.array([80, 100, 100])
        policies = {name: rule(hits) for name in ("Timeout", "Matched", "Curvature")}
        rows, contrasts = summarize("mock", 1, DEADLINE, hits, policies, 1000, 5, B=32)
        self.assertTrue(all(r["auc"] is None and r["break_even_timeout"] is None for r in rows))
        self.assertTrue(all(r["pct"] == r["low"] == r["high"] == 0 for r in contrasts))

    def test_zero_solves_and_zero_reference_cost_are_undefined(self):
        for t in (MISS, 0):
            hits = np.full(10, t)
            policies = {name: rule(hits) for name in ("Timeout", "Matched", "Curvature")}
            rows, contrasts = summarize("mock", 1, DEADLINE, hits, policies, 2, 17, B=64)
            self.assertTrue(all(row["auc"] is None and row["vs_timeout_pct"] is None for row in rows))
            self.assertTrue(all(r["pct"] is r["low"] is r["high"] is None for r in contrasts))
            self.assertEqual(rows[-1]["cost"], None if t == MISS else 0)

    def test_misaligned_samples_are_rejected(self):
        hits, policies = example()
        policies["Matched"]["success"] = np.array([False])
        with self.assertRaisesRegex(ValueError, "one value per start"):
            summarize("mock", 1, DEADLINE, hits, policies, 10, 0)


class BootstrapTests(unittest.TestCase):
    def test_percentiles_match_explicit_shared_index_loop(self):
        hits = np.r_[np.arange(110, 1500, 50), MISS, MISS]
        policies = dict(Timeout=rule(hits, step=MISS), Matched=rule(hits, warn=[29]),
                        Curvature=rule(hits, warn=[27, 28, 29], fee=18))
        B = 513  # Exercise full and partial batches.
        _, rows = summarize("mock", 1, DEADLINE, hits, policies, 15, 7, B=B)
        rng = np.random.default_rng(7)
        draws = {"Matched": [], "Timeout": []}
        for _ in range(B):
            indices = rng.integers(len(hits), size=len(hits))
            costs = {name: p["cost"][indices].sum() / p["success"][indices].sum()
                     for name, p in policies.items()}
            for name in draws:
                draws[name].append(100 * (costs["Curvature"]/costs[name] - 1))
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["valid_boot"], B)
            expected = np.percentile(draws[row["reference"]], [.25, 99.75])
            np.testing.assert_allclose([row["low"], row["high"]], expected)

    def test_undefined_resamples_do_not_support_a_benefit(self):
        hits = np.array([150, 350])
        policies = dict(Timeout=rule(hits), Matched=rule(hits, warn=[1]), Curvature=rule(hits))
        _, rows = summarize("mock", 1, DEADLINE, hits, policies, 0, 42, B=100)
        timeout, matched = rows
        self.assertEqual((timeout["low"], timeout["high"]), (0., 0.))
        self.assertLess(matched["valid_boot"], 100)
        self.assertIsNotNone(matched["pct"])
        self.assertIsNone(matched["low"])
        self.assertIsNone(matched["high"])


if __name__ == "__main__":
    unittest.main()
