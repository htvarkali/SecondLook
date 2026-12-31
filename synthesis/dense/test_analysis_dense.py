"""Synthetic paired measurements, independent of the dense training data."""
import json
import unittest

import numpy as np

import analysis_dense as s


def example():
    def row(arm, i):
        cost = {"proxy": 90, "quota": 95}.get(arm, 100) * (i+1)
        return dict(seed=100+i, first=112, hit=112, ns=cost, train_ns=cost-7,
                    setup_ns=3, order_ns=1, check_ns=3, items=1024,
                    invalid=0, wrong=0, mismatch=0)
    return {arm: [row(arm, i) for i in range(24)] for arm in s.ARMS}


class DenseStatsTests(unittest.TestCase):
    def test_matched_ratios_and_distinct_quota_comparison(self):
        result = s.summarize(example())
        self.assertEqual(set(result["proxy_vs"]), set(s.ARMS) - {"proxy"})
        self.assertEqual(len(result["proxy_vs"]), 11)
        self.assertTrue(all(result[k] for k in ("method", "strongest", "all", "quota_win")))
        for comp, pct in ((result["proxy_vs"]["full"], 10), (result["quota_vs_old"], 5)):
            self.assertEqual(comp["undefined"], 0)
            np.testing.assert_allclose([comp["percent"], *comp["ci998"], *comp["halves"]], pct)
            self.assertEqual(comp["ci998"], comp["strict"]["ci998"])
        json.dumps(result, allow_nan=False)

    def test_hits_and_twelve_start_blocks(self):
        data = example()
        for i, row in enumerate(data["late"]):
            row["hit"] = (112 if i == 0 else 120) if i < 12 else None
        result = s.summarize(data)
        arm = result["arms"]["late"]
        self.assertEqual((arm["verified"], arm["strict"], arm["lost"], arm["delayed"]),
                         (12, 1, 12, 11))
        self.assertEqual(arm["delay_updates"], 88)
        self.assertEqual(arm["items_per_hit"], 2048)
        self.assertAlmostEqual(arm["strict_ms"], 12 * arm["ms_per_hit"])
        self.assertAlmostEqual(arm["ms_per_hit"], sum(arm["ms_components"].values()))
        comp = result["proxy_vs"]["late"]
        self.assertAlmostEqual(comp["percent"], 55)
        self.assertAlmostEqual(comp["halves"][0], 10)
        self.assertIsNone(comp["halves"][1])
        # Proportional paired costs cancel, leaving only the sampled hit fraction.
        ids = np.random.Generator(np.random.PCG64(875013)).integers(24, size=(20000, 24))
        for limit, comparison in ((12, comp), (1, comp["strict"])):
            hits = (ids < limit).sum(axis=1)
            self.assertEqual(comparison["undefined"], int(sum(hits == 0)))
            samples = 100 * (1 - .9 * hits[hits > 0] / 24)
            np.testing.assert_allclose(comparison["ci998"], np.percentile(samples, [.1, 99.9]))

    def test_no_hits_and_nested_gates(self):
        data = example()
        for row in data["schedule"]:
            row["hit"] = None
        result = s.summarize(data)
        comp = result["proxy_vs"]["schedule"]
        self.assertIsNone(comp["percent"])
        self.assertEqual(comp["ci998"], [None, None])
        self.assertEqual(comp["undefined"], 20_000)
        self.assertTrue(result["strongest"])
        self.assertFalse(result["all"])
        json.dumps(result, allow_nan=False)
        data["single"] = data["proxy"]
        result = s.summarize(data)
        self.assertTrue(result["method"])
        self.assertFalse(result["strongest"])
        data["uniform"] = data["proxy"]
        result = s.summarize(data)
        self.assertFalse(result["method"])
        self.assertTrue(result["quota_win"])
        data["old"] = data["quota"]
        self.assertFalse(s.summarize(data)["quota_win"])
        self.assertFalse(s._passes(dict(percent=3, ci998=[0, 8])))
        self.assertTrue(s._passes(dict(percent=3, ci998=[.01, 8])))
        self.assertFalse(s._passes(dict(percent=2.99, ci998=[.01, 8])))

    def test_eligibility(self):
        data = example()
        for i in range(5):
            for rows in data.values():
                rows[i].update(first=None, hit=None)
            if i >= 3:
                self.assertEqual(s.summarize(data)["eligible"], i == 3)
        for arm in ("proxy", "fixed", "move", "old", "quota"):
            data = example()
            data[arm][0]["hit"] = 120
            self.assertFalse(s.summarize(data)["eligible"])
        for key in ("mismatch", "invalid"):
            data = example()
            data["late_move"][-1][key] = 1
            result = s.summarize(data)
            self.assertFalse(any(result[k] for k in ("eligible", "method", "quota_win")))

    def test_reject_unmatched_or_invalid_clocks(self):
        for key, value in (("first", 120), ("hit", 80), ("seed", 777),
                           ("ns", 20), ("setup_ns", float("nan")), ("items", -1)):
            data = example()
            data["quota"][0][key] = value
            with self.assertRaises(ValueError):
                s.summarize(data)
        data = example()
        data["old"].pop()
        with self.assertRaises(ValueError):
            s.summarize(data)


if __name__ == "__main__":
    unittest.main()
