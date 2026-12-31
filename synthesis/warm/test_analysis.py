"""Synthetic receipts, no study logs, model training or device access."""
from collections import Counter
import json
import unittest

import numpy as np

import analysis as w

N = w.a.N


def event(key, new):
    return dict(key=list(key), new=new, digest=w.key_digest(w.af.search.cutoffs(*key)))


def record(arm, i):
    """All-correct checks at the last update. Store lookup costs one of three ns."""
    full = arm == "full"
    rows = []
    for j in range(8):
        check = dict(errors=bytes(N // 8).hex(), step=176, train_ns=1, check_ns=1,
                     rejected=False, chunks=[N] if full else [1024, N - 1024])
        rows.append(dict(seed=w.seed("fashion", i) + j, setup_ns=1, hit=176,
                         checks=[check], wall_ns=3, total_ns=3))
    return dict(rows=rows, base=w.seed("fashion", i), switched=False, scores=[],
                packing_ns=0 if full else 3, store_ns=0 if full else 1, extraction_ns=0,
                sorting_ns=0, repack_ns=0, elapsed_ns=24 if full else 27,
                variant=w.alias(arm), strategy=arm, task="fashion", arm=w.alias(arm),
                table_log=[] if full else [event((N, 1024, 1, 10), i == 0)])


class WarmAnalysisTests(unittest.TestCase):
    def test_memoization_and_digest(self):
        k, j = (10, 4, 7, 3), (10, 6, 7, 7)
        logs = [event(k, True), event(j, True), event(k, False)]
        resident, reference = set(), {}
        c = w.check_log(logs, [k, j, k], resident, reference)
        self.assertEqual((c["table_misses"], c["table_hits"], c["table_entries"]), (2, 1, 16))
        self.assertEqual(w.check_log([event(k, False)], [k], resident, reference)["table_hits"], 1)
        self.assertEqual(w.check_log([event(k, True)], [k], set(), reference)["table_entries"], 8)
        for bad in (logs[::-1], logs[1:], [dict(logs[0], new=False), *logs[1:]],
                    [*logs[:2], dict(logs[2], digest="0" * 64)]):
            with self.assertRaises(ValueError):
                w.check_log(bad, [k, j, k], set(), reference)

    def test_switched_rules(self):
        plan = dict(target=N - 5, rules=dict(
            uniform=dict(census=0, lengths=[2048], spends=[10]),
            union=dict(census=100, lengths=[1024, 11264], spends=[2, 8]),
            bet=dict(kind="bet", census=0)))
        v = np.zeros(N, np.int8)
        v[:1025] = -1
        r = dict(variant="union", switched=True, scores=[dict(dtype=v.dtype.str, hex=v.tobytes().hex())])
        first = (N, 2048, 5, 10)
        self.assertEqual(w.table_keys(r, plan), [first, (N - 1025, 2048 - 1025, 5, 2)])
        for variant in ("bet", "python_uniform"):
            self.assertEqual(w.table_keys(dict(r, variant=w.alias(variant), switched=variant=="bet"), plan),
                             [first])

    def test_charges_and_python_identity(self):
        plan = dict(start=176, late=176, target=N - 1, rules=dict(
            uniform=dict(census=0, lengths=[1024], spends=[10], abandon=False)))
        prices = {N: N, 1024: 1024, N - 1024: N - 1024}
        reference = {}
        for arm in ("full", "uniform", "python_uniform"):
            resident = set()
            for i in range(2):
                r, full = record(arm, i), record("full", i)
                args = full, "fashion", i, arm, plan, prices, resident, reference
                counts = w.check_record(r, *args)
                self.assertEqual(counts["strict"], 8)
                self.assertEqual(counts["table_hits"], int(i and arm != "full"))
                self.assertEqual(counts["elapsed_ns"], sum(counts[k] for k in w.a.COMPONENTS))
                with self.assertRaises(ValueError):
                    w.check_record(dict(r, store_ns=4), *args)
                with self.assertRaises(ValueError):
                    w.check_record(dict(r, elapsed_ns=r["elapsed_ns"] - 1), *args)
        self.assertEqual(len(reference), 1)

    def test_warm_draws_and_full_point(self):
        x = np.tile([2, 1, 1], (20, 1))
        y = np.tile([4, 1, 1], (20, 1))
        x[0, 0] = 42
        draws = np.array([[1]*19, [2]*19, list(range(1, 20))])
        c = w.contrast(x, y, draws, 1)
        self.assertEqual(c["percent"], 0.)
        self.assertEqual(c["warm_percent"], 50.)
        self.assertEqual(c["ci975"], [50., 50.])
        self.assertEqual(c["halves"], [-50., 50.])
        x[1, 2] = 0
        self.assertEqual(w.contrast(x, y, draws, 2)["undefined"], 1)

    def test_claims(self):
        # Legacy is faster than Margin here but is only an equivalence control.
        rows = {k: [Counter(elapsed_ns={"legacy": 80, "margin": 90}.get(k, 100),
                            verified=6, strict=6)] * 20 for k in w.ARMS}
        out = w.summarize(rows, "fashion", True, True)
        json.dumps(out, allow_nan=False)
        self.assertTrue(out["strongest"])
        self.assertEqual(out["uniform_vs_python"]["percent"], 0.)
        arms, vs = out["arms"], out["primary_vs"]
        for x, y in ((True, False), (False, True)):
            self.assertFalse(w.gates(arms, vs, x, y)["method"])
        for key, flag, value in (("full", "verified", 119), ("bet", "disagreements", 1),
                                 ("margin", "first_differences", 1), ("uniform", "first_differences", 1)):
            altered = dict(arms)
            altered[key] = {**arms[key], flag: value}
            self.assertFalse(w.gates(altered, vs, True, True)["method"])
        vs["python_uniform"]["ci975"][0] = 0.
        self.assertTrue(w.gates(arms, vs, True, True)["method"])
        self.assertFalse(w.gates(arms, vs, True, True)["strongest"])
        vs["uniform"]["percent"] = 2.99
        self.assertFalse(w.gates(arms, vs, True, True)["method"])


if __name__ == "__main__":
    unittest.main()
