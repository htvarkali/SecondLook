"""Independent synthetic frozen-item update and exact rank checks."""
import platform
import tempfile
import unittest

import numpy as np

import online_rank as online


def update(x, table, seen, event, rate):
    u, p, *negatives = event
    seen[u, p] = True
    for q in negatives:
        delta = table[p] - table[q]
        gap = np.cumsum(x[u]*delta, dtype=np.float32)[-1]
        z = np.exp(-abs(gap))
        g = (z if gap > 0 else np.float32(1))/(np.float32(1)+z)
        x[u] += np.float32(rate)*(g*delta - np.float32(.001)*x[u])


def oracle(x, table, seen, targets):
    def quant(a):
        return np.clip(np.rint(128*a), -127, 127).astype(np.int64)
    scores = quant(x) @ quant(table).T
    truth = scores[np.arange(len(x)), targets, None]
    better = (scores > truth) | ((scores == truth) & (np.arange(len(table)) < targets[:, None]))
    return int(((better & ~seen).sum(1) < 10).sum())


@unittest.skipUnless(platform.system() == "Darwin" and platform.machine() == "arm64",
                     "Apple silicon required")
class OnlineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as path:
            online.build(path)

    def test_oracle(self):
        rng = np.random.default_rng(117)
        rate = .05
        for m in (9, 16, 81, 264):
            n = 76
            table = rng.normal(0, .37, size=(m, 32)).astype(np.float32)
            targets = rng.integers(m, size=n, dtype=np.int32)
            order = rng.permutation(m).astype(np.int32)
            x = np.zeros((n, 32), np.float32)
            seen = np.zeros((n, m), bool)
            models = {k: online.Engine(table, 12, targets, order, rate, k)
                      for k in online.POLICIES}
            for i in range(31):
                events = []
                for _ in range(0 if not i else 21):
                    u = rng.integers(n)
                    picks = rng.choice(m, size=5, replace=False)
                    if picks[0] == targets[u]:
                        picks = picks[::-1]
                    events.append([u, *picks])
                    update(x, table, seen, events[-1], rate)
                events = np.asarray(events, dtype=np.int32).reshape(-1, 6)
                hits = oracle(x, table, seen, targets)
                goal = min(n, max(1, hits + [0, 1, 8, -3, 32][i % 5]))
                for policy, model in models.items():
                    model.advance(events)
                    r = model.check(goal)
                    self.assertEqual(r["passed"], hits >= goal, (policy, i, m))
                    self.assertIn(r["hits"], (hits, -1))
                    if policy in ("Dirty", "Census", "EagerWitness"):
                        self.assertEqual(r["hits"], hits)
                    self.assertLessEqual(r["reused"], r["rows"])
                    self.assertTrue(0 <= r["slack"] <= max(0, goal-1-hits))
                    if r["passed"] or policy in ("Census", "Rescan"):
                        self.assertEqual(r["slack"], 0)

    def test_reserve_and_mask(self):
        # With all-zero scores the ID tie rule alone decides every query.
        items = np.zeros((64, 32), np.float32)
        order = np.arange(63, -1, -1, dtype=np.int32)
        targets = np.full(80, 10, np.int32)
        def new(policy):
            return online.Engine(items, 0, targets, order, .05, policy)
        events = np.array([[u, 11, 2, 3, 4, 5] for u in range(80)], dtype=np.int32)
        for policy, rows in (("Lazy", 1), ("Stack", 1), ("Witness", 1), ("Recent", 1),
                             ("Reserve", 33), ("Dirty", 80), ("EagerWitness", 80)):
            model = new(policy)
            model.advance(events)
            model.advance(events)  # Each updated user is queued only once.
            r = model.check(80)
            self.assertEqual((r["rows"], r["slack"]), (rows, rows-1))
            if policy in ("Witness", "Recent", "EagerWitness"):
                self.assertEqual((r["pairs"], r["reused"]), (10*rows, rows))
            events2 = events.copy()
            events2[:, 1] = 0  # Excludes a previous witness. Item 10 is now a hit.
            model.advance(events2)
            self.assertEqual(model.check(80)["hits"], 80)

    def test_history_and_errors(self):
        tri = np.array([[0, 1, 2], [1, 3, 5]], np.int32)
        a = online.pretrain(2, 6, 7, .1, tri)
        b = online.pretrain(2, 6, 7, .1, tri)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, online.pretrain(2, 6, 7, .1, tri[:0])))
        ids = np.arange(6, dtype=np.int32)
        with self.assertRaises(ValueError):
            online.Engine(a, 0, ids, ids*0, .1, "Dirty")
        model = online.Engine(a, 0, ids, ids, .1, "Dirty")
        with self.assertRaises(ValueError):
            model.advance(np.array([[0, 0, 2, 3, 4, 5]], np.int32))
        model.close()
        with self.assertRaises(RuntimeError):
            model.check(5)


if __name__ == "__main__":
    unittest.main()
