"""Synthetic paired clocks and hit paths for the scale study."""

import json
import unittest

import numpy as np
import stats_scale as s


def example():
    def row(i, cost):
        return dict(seed=700+i, ns=cost, train_ns=cost-4, setup_ns=1,
                    check_ns=2, order_ns=1, items=1024, first=40, hit=40,
                    mismatch=0, invalid=0, wrong=0)
    return {a: [row(i, (95 if a == "move" else 100)*(i+1)) for i in range(18)]
            for a in s.ARMS}


class PairedTests(unittest.TestCase):
    def test_matched_blocks_and_alternatives(self):
        result = s.summarize(example())
        self.assertTrue(result["method"] and result["strongest"])
        self.assertEqual(set(result["primary_vs"]), set(s.ARMS) - {"move"})
        self.assertEqual(set(result["later_vs"]), {"late", "schedule"})
        c = result["primary_vs"]["full"]
        self.assertEqual(c["undefined"], 0)
        np.testing.assert_allclose([c["percent"], *c["halves"], *c["ci9875"]], 5.0)
        self.assertEqual(result["later_vs"]["schedule"]["percent"], 0)
        json.dumps(result, allow_nan=False)

    def test_delayed_lost_and_strict_bootstrap(self):
        data = example()
        for i, r in enumerate(data["late"]):
            r["hit"] = (40 if i == 0 else 44) if i < 9 else None
        result = s.summarize(data)
        arm = result["arms"]["late"]
        self.assertEqual((arm["verified"],arm["strict"],arm["delayed"],arm["lost"]), (9,1,8,9))
        self.assertEqual(arm["delay_updates"],32)
        self.assertEqual(arm["items_per_hit"],2048)
        self.assertAlmostEqual(arm["ms_per_hit"],sum(arm["ms_components"].values()))
        self.assertAlmostEqual(arm["strict_ms"],9 * arm["ms_per_hit"])
        comp = result["primary_vs"]["late"]
        self.assertAlmostEqual(comp["percent"],52.5)
        self.assertAlmostEqual(comp["halves"][0],5.0)
        self.assertIsNone(comp["halves"][1])
        # Here paired costs cancel. Only the sampled hit fraction is random.
        ids = np.random.Generator(np.random.PCG64(197021)).integers(18,size=(20000,18))
        for limit, c in ((9,comp),(1,comp["strict"])):
            hits = (ids < limit).sum(axis=1)
            self.assertEqual(c["undefined"],int(sum(hits == 0)))
            vals = 100 * (1 - .95 * hits[hits > 0]/18)
            np.testing.assert_allclose(c["ci9875"],np.percentile(vals,[.625,99.375]))

    def test_no_verified_success(self):
        data = example()
        for r in data["schedule"]:
            r["hit"] = None
        result = s.summarize(data)
        c = result["primary_vs"]["schedule"]
        self.assertTrue(result["method"])
        self.assertFalse(result["strongest"])
        self.assertIsNone(c["percent"])
        self.assertEqual(c["ci9875"], [None,None])
        self.assertEqual(c["undefined"], 20000)
        self.assertIsNone(result["arms"]["schedule"]["ms_per_hit"])
        json.dumps(result,allow_nan=False)

    def test_gates(self):
        data = example()
        data["fixed"][0]["hit"] = 48
        self.assertFalse(s.summarize(data)["eligible"])
        data = example()
        data["schedule"][0]["invalid"] = 1
        self.assertFalse(s.summarize(data)["method"])
        data = example()
        data["margin"][4]["mismatch"] = 1
        self.assertFalse(s.summarize(data)["method"])
        self.assertFalse(s._passes({"percent":3,"ci9875":[0,4]}))
        self.assertTrue(s._passes({"percent":3,"ci9875":[.001,4]}))
        self.assertFalse(s._passes({"percent":2.999,"ci9875":[1,4]}))

    def test_reject_invalid_pairs_or_clocks(self):
        for key, val in (("seed",704),("first",42),("hit",39),("items",-1),
                         ("ns",17),("check_ns",float("inf"))):
            data = example()
            data["uniform"][0][key] = val
            with self.assertRaises(ValueError):
                s.summarize(data)
        data = example()
        data["move"].pop()
        with self.assertRaises(ValueError):
            s.summarize(data)


if __name__ == "__main__":
    unittest.main()
