import json
import unittest
from unittest.mock import patch

from diagnostics.policies import METHODS, evaluate, fit
from diagnostics.policies.paired import tables


def records(start, times, split):
    rows = []
    for i, hit in enumerate(times):
        end = 80 if hit is None else hit
        history = [.1 + (start+i) % 5/10]*(1+end//5)
        if hit is not None:
            history[-1] = .8
        cheap = [(start+i) % 7]*24
        if end > 10:
            cheap[1:12:5] = history[:3]
        rows.append(dict(cell="A", split=split, seed=start+i, method="Record", hit=hit,
                         accuracy=history, target=.75, stop=end,
                         cheap=cheap if end > 10 else [], extra=[i % 3]*4 if end > 10 else []))
    return rows


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.p = fit(records(0, [70, 80, None, 65]*16, "fit"),
                     records(100, [80, 75, None]*8, "tune"), trees=7)
        self.data = {("A", "test"): records(200, [0, 5, 10, 15, 20, 80, None], "test"),
                     ("A", "shift"): records(300, [None, None], "shift")}

    def test_complete_tables(self):
        actions, summary = tables({"A": self.p}, self.data)
        json.dumps((actions, summary), allow_nan=False)
        self.assertEqual(len(actions), 9*len(METHODS))
        self.assertEqual(len(summary), 2*len(METHODS))
        self.assertTrue(all(r["success"] and not r["gate"] and r["fee"] == 0
                            for r in actions if r["hit"] in (0, 5, 10)))
        self.assertTrue(all(r["cost"] is None and r["vs_cheap_pct"] is None
                            for r in summary if r["split"] == "shift"))
        paid = next(r for r in summary if r["split"] == "test" and r["method"] == "Paid")
        self.assertEqual((paid["early"], paid["live"], paid["fee"], paid["buy_rate"]), (3, 4, 16, 1))
        for table in (actions, summary):
            self.assertTrue(all(tuple(r) == tuple(table[0]) for r in table))

    def test_all_early(self):
        self.data["A", "test"] = records(200, [0, 5], "test")
        _, summary = tables({"A": self.p}, self.data)
        self.assertTrue(all(r["gate_rate"] is None and r["cost"] == 2.5
                            for r in summary if r["split"] == "test"))

    def test_tamper_detection(self):
        for field in ("gate", "bought", "stop", "cost", "success", "limit", "hit"):
            original, paired = evaluate(self.p, self.data["A", "test"])
            a = next(r for r in paired if r["method"] == "Selective" and r["hit"] == 80)
            a[field] = 1-a[field]
            with self.subTest(field=field), patch("diagnostics.policies.paired.evaluate",
                                                  return_value=(original, paired)):
                with self.assertRaisesRegex(ValueError, "decision audit"):
                    tables({"A": self.p}, self.data)

    def test_cohort_and_prefix_integrity(self):
        with self.assertRaises(ValueError):
            tables({"A": self.p}, {("A", "test"): self.data["A", "test"]})
        self.data["A", "shift"][0]["seed"] = 201
        with self.assertRaises(ValueError):
            tables({"A": self.p}, self.data)
        self.data["A", "shift"][0]["seed"] = 300
        self.data["A", "test"][-1]["cheap"][11] = .99
        with self.assertRaisesRegex(ValueError, "monitor prefix"):
            tables({"A": self.p}, self.data)


if __name__ == "__main__":
    unittest.main()
