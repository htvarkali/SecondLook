import itertools
import json
import unittest

import numpy as np

from diagnostics.policies.policy import (CUTS, H, METHODS, T, U, _arrays, _routes, comparison,
                                         evaluate, fit, information)


def row(seed, hit):
    stop = hit if hit is not None else 80
    history = [.2]*(1+stop//5)
    if hit is not None:
        history[-1] = .8
    return dict(cell="tiny", target=.75, seed=seed, method="Record", hit=hit, stop=stop,
                accuracy=history, cheap=[float(seed % 3)]*24 if stop > T else [],
                extra=[float(seed % 2)]*4 if stop > T else [])


def replay(times, a, b, c=80):
    """Exercise all gated paths, with actions specified independently of the models."""
    h = np.array([81 if i is None else i for i in times])
    gate = h > T
    routes = _routes(h, np.array(a), np.array(a), np.array(b), gate, c)
    paired = []
    for method, (limits, gates, buys) in routes.items():
        for i, limit in enumerate(limits):
            paired.append(dict(method=method, seed=i, hit=times[i], gate=bool(gates[i]),
                               cost=int(min(h[i], limit)+H*buys[i]), limit=int(limit),
                               success=bool(h[i] <= limit)))
    return paired


class PolicyTests(unittest.TestCase):
    def test_exact_mimic_and_disagreement_bound(self):
        for c, hit, a, b in itertools.product(CUTS, [*range(0, 81, 5), None], (0, 1), (0, 1)):
            # An unaffected early hit makes all sample ratios defined.
            rows = replay([10, hit], [1, a], [1, b], c)
            report = comparison(rows, c)
            self.assertLessEqual(report["net"], report["net_upper"]+1e-10)
            pay = next(r for r in rows if r["seed"] == 1 and r["method"] == "Selective")
            mimic = next(r for r in rows if r["seed"] == 1 and r["method"] == "OracleMimic")
            self.assertGreaterEqual(mimic["success"], pay["success"])
            self.assertLessEqual(mimic["cost"] - pay["cost"], (U-T)*(1-a)-H*pay["gate"])
            if a == b:
                wait = next(r for r in rows if r["seed"] == 1 and r["method"] == "Wait")
                self.assertEqual((mimic["cost"], mimic["success"]), (wait["cost"], wait["success"]))

    def test_intervening_hit_and_harm(self):
        report = comparison(replay([15, 20, None], [0, 1, 0], [0, 0, 1]), 80)
        self.assertEqual((report["during"], report["lost"], report["extra"]), (1, 1, 0))
        self.assertEqual(report["delta_hits"], 0)
        self.assertEqual(report["delta_work"], 10-12+65-5)
        self.assertAlmostEqual(report["net_upper"], report["net"])
        self.assertGreater(report["net"], 0)

    def test_threshold_is_sharp(self):
        for n in (4, 5):
            rows = replay([None]*n+[20], [0]*n+[1], [0]*n+[1])
            self.assertEqual(comparison(rows, 80)["net"], n-4)

    def test_information_and_fallback(self):
        cdf = np.array([[.5, .5], [1., 1.], [0., 0.]])
        np.testing.assert_allclose(information(cdf, np.array([15, 20]), 15.), [5, 0, 0])
        p = fit([row(1, None)], [row(2, None)], trees=3)
        summary, records = evaluate(p, [row(3, None)])
        self.assertTrue(all(r["cost"] is None for r in summary))
        self.assertIsNone(comparison(records, p.cutoff)["net"])
        self.assertFalse(any(r["bought"] for r in records if r["method"] == "Selective"))
        json.dumps(p.spec(), allow_nan=False)

    def test_prefix_only_and_baseline_identity(self):
        data = [row(i, [10, 15, 20, 80, None][i % 5]) for i in range(100)]
        p = fit(data[:60], data[60:80], trees=5)
        with self.assertRaises(ValueError):
            evaluate(p, data[79:])
        with self.assertRaises(ValueError):
            fit(data[:60], data[59:80])
        rows = data[80:]
        expected = p.base.evaluate(_arrays(rows)[:3])["TimeCheap"]
        summary, paired = evaluate(p, rows)
        self.assertEqual(len(summary), len(METHODS))
        self.assertEqual(len(paired), len(rows)*len(METHODS))
        np.testing.assert_array_equal([r["cost"] for r in paired if r["method"] == "Cheap"],
                                      expected["cost"])
        self.assertTrue(all(r["cost"] == 10 and not r["bought"]
                            for r in paired if r["hit"] == 10))
        changes = [dict(r, extra=[1e6]*4) if r["extra"] else r for r in rows]
        changed = evaluate(p, changes)[1]
        self.assertEqual([r for r in paired if r["method"] in ("Cheap", "Wait", "WaitAll")],
                         [r for r in changed if r["method"] in ("Cheap", "Wait", "WaitAll")])
        self.assertEqual([r["gate"] for r in changed], [r["gate"] for r in paired])

    def test_reject_censored(self):
        p = fit([row(1, 20)], [row(2, 15)], trees=3)
        with self.assertRaises(ValueError):
            evaluate(p, [dict(row(3, None), stop=15)])


if __name__ == "__main__":
    unittest.main()
