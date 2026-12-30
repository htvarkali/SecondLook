import itertools
import json
import unittest
from fractions import Fraction as F

import numpy as np

from diagnostics import policies
from frontiers.comparisons import evaluate, fit
from frontiers.comparisons.benchmark import _crossing, _routing


def samples(start, hits):
    rows = []
    for offset, hit in enumerate(hits):
        live = hit is None or hit > 10
        stop = hit if hit is not None else 80
        history = [.1]*(stop//5+1)
        if hit is not None:
            history[-1] = .8
        cheap = [offset % 3]*24
        if live:
            cheap[1:12:5] = history[:3]
        rows.append(dict(cell="custom", seed=start+offset, target=.75, hit=hit,
                         method="Record", stop=stop, accuracy=history,
                         cheap=cheap if live else [], extra=[offset % 8]*4 if live else [],
                         control=[offset % 5]*4 if live else []))
    return rows


def action(hit, stop, buy=False):
    return dict(hit=hit, stop=stop, cost=stop+4*buy, bought=buy,
                gate=buy, success=hit is not None and hit <= stop)


class ComparisonTests(unittest.TestCase):
    def test_enumerated_uniform_subset_including_early_hit(self):
        cheap = [action(5, 5), action(30, 10), action(None, 80), action(80, 80)]
        full = [cheap[0], action(30, 30, True), action(None, 10, True), action(80, 10, True)]
        routes = [[full[j] if j in group else cheap[j] for j in range(4)]
                  for group in itertools.combinations(range(1, 4), 2)]
        expected = {k: F(sum(a[k] for route in routes for a in route), len(routes))
                    for k in ("cost", "success", "gate", "bought")}
        for route in routes:
            observed, terms = _routing(cheap, full, route)
            self.assertEqual(observed, expected)
            selected_hits = sum(a["success"] for a in route)
            ratio = sum(a["cost"] for a in route)/selected_hits
            self.assertAlmostEqual(terms["selected_minus_random"], ratio-expected["cost"]/expected["success"])
            self.assertAlmostEqual(terms["live_covariance"]*3/selected_hits, terms["selected_minus_random"])
            self.assertAlmostEqual(terms["p"], 2/3)
            self.assertEqual(terms["centered_fees"], 0)

    def test_fee_crossing_and_zero_denominators(self):
        total = dict(cost=22, bought=2, success=1)
        self.assertEqual(_crossing(total, F(20)), 3)
        self.assertEqual(_crossing(total, F(12)), -1)
        self.assertIsNone(_crossing(dict(total, bought=0), F(20)))
        self.assertIsNone(_crossing(dict(total, success=0), F(20)))
        p = fit(samples(0, [None]), samples(10, [None]), trees=3)
        summary, terms = evaluate(p, samples(100, [None]))
        self.assertTrue(all(r["cost"] is None for r in summary))
        self.assertTrue(all(r["selected_minus_random"] is None for r in terms))
        summary, terms = evaluate(p, samples(100, [0, 5]))
        self.assertTrue(all(r["cost"] == 2.5 for r in summary))
        self.assertTrue(all(r["live_covariance"] is None and r["p"] is None for r in terms))
        json.dumps((summary, terms), allow_nan=False)

    def test_control_matches_independent_refit(self):
        fit_rows = samples(0, [10, 15, 40, 70, None]*16)
        tune_rows = samples(100, [40, 70, None]*7)
        fresh = samples(200, [0, 15, 40, 70, None]*4)

        def swap(rows):
            return [dict(r, extra=r["control"]) for r in rows]

        b = fit(fit_rows, tune_rows, trees=11)
        q = policies.fit(swap(fit_rows), swap(tune_rows), trees=11)
        self.assertEqual(b.primary.spec(), q.spec())
        self.assertIs(b.control.base.models["TimeCheap"], b.primary.base.models["TimeCheap"])
        x = np.array([r["cheap"]+r["control"] for r in fresh if r["cheap"]])
        np.testing.assert_array_equal(b.control.base.models["TimeRich"].predict(x),
                                      q.base.models["TimeRich"].predict(x))
        summary, _ = evaluate(b, fresh)
        by_name = {r["method"]: r for r in summary}
        for r in policies.evaluate(q, swap(fresh))[0]:
            if r["method"] in ("Selective", "Paid"):
                other = by_name[r["method"]+"Control"]
                self.assertEqual((r["spend"], r["solves"]), (other["spend"], other["solves"]))
        for name in ("Random", "RandomControl", "SelectiveControl"):
            self.assertEqual(by_name["Selective"]["bought"], by_name[name]["bought"])

    def test_transfer_and_isolation(self):
        b = fit(samples(0, [30, None]*10), samples(30, [30, None]*4), trees=5)
        fresh = samples(60, [15, 30, None])
        other = [dict(r, cell="elsewhere") for r in fresh]
        with self.assertRaises(ValueError):
            evaluate(b, other)
        transferred, _ = evaluate(b, other, transfer=True)
        self.assertEqual([r["cost"] for r in transferred], [r["cost"] for r in evaluate(b, fresh)[0]])
        self.assertTrue(all(r["source"] == "custom" and r["cell"] == "elsewhere" for r in transferred))
        with self.assertRaises(ValueError):
            evaluate(b, [dict(other[0], seed=0)], transfer=True)
        with self.assertRaises(ValueError):
            evaluate(b, [dict(fresh[0], control=[1])])


if __name__ == "__main__":
    unittest.main()
