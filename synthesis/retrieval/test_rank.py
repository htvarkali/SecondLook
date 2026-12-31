"""Synthetic all-pairs oracle. No MovieLens interactions or training needed."""
import platform
import tempfile
import unittest

import numpy as np

import rank


def fixture(n=329, m=113):
    rng = np.random.default_rng(9)
    seen = (rng.random((n, m)) < np.linspace(.03, .24, m)).astype(np.uint8)
    target = rng.integers(m, size=n)
    seen[np.arange(n), target] = 0
    return dict(n_users=n, n_items=m, seen=seen, pairs=np.ascontiguousarray(np.argwhere(seen), np.int32),
                queries=np.column_stack((np.arange(n), target)).astype(np.int32))


def oracle(data, seed):
    # NumPy's legacy MT matches the native raw 32-bit generator for integer seeds.
    n, m = data["n_users"], data["n_items"]
    raw = np.random.RandomState(seed).randint(0, 2**32, (n+m, 32), dtype=np.uint32)
    x = ((raw >> 9).astype(np.float32)-np.float32(4194303.5))*np.float32(.17320508075688773/4194304)
    x = np.clip(np.rint(x*128), -127, 127).astype(np.int64)
    return x[:n] @ x[n:].T


def outrank(data, score):
    u, t = data["queries"].T
    s = score[u]
    truth = score[u, t, None]
    return (((s > truth) | ((s == truth) & (np.arange(s.shape[1]) < t[:, None]))) &
            (data["seen"][u] == 0))


@unittest.skipUnless(platform.system() == "Darwin" and platform.machine() == "arm64",
                     "Apple silicon Accelerate required")
class RankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as path:
            rank.build(path)

    def test_exact(self):
        data = fixture()
        out = outrank(data, oracle(data, 443))
        n, m = out.shape
        for popular in (False, True):
            model = rank.Model(data, 443, .05, popular)
            order = (np.argsort(-data['seen'].sum(axis=0, dtype=int), kind="stable")
                     if popular else np.arange(m))
            for depths in ([m], [1, 17, 64, 97, m], [15, 31, 33, m]):
                live = [int(np.sum(out[:, order[:d]].sum(1) < 10)) for d in depths]
                pairs = int(np.dot(np.diff([0]+depths), [n]+live[:-1]))
                hits = live[-1]
                for t in (1, hits, hits+1, n//2, n):
                    for mode in rank._MODES:
                        r = model.score(depths, t, mode)
                        self.assertEqual(r["passed"], hits >= t)
                        self.assertIn(r["pass_count"], (-1, hits))
                        self.assertGreater(r["pairs"], 0)
                        self.assertLessEqual(r["pairs"], m*n)
                        self.assertEqual(r["live"], live[:len(r["live"])])
                        if mode == "matrix":
                            self.assertEqual((r["pairs"],r["live"],r["pass_count"]), (pairs,live,hits))
                        if mode == "row":
                            self.assertEqual(r["live"], [])
            self.assertLess(model.score([m], 1, "priority")["pairs"], n*m)
            self.assertLess(model.score([32, m], n, "nested")["pairs"], n*m)

    def test_tied_cutoff(self):
        data = fixture(700, 159)
        score = oracle(data, 88)
        # Select two movies with identical scores. Mask all but nine better items.
        for u, s in enumerate(score):
            ranked = np.argsort(-s, kind="stable")
            ties = np.where(np.diff(s[ranked])[9:] == 0)[0]
            if len(ties):
                k = 9 + ties[0]
                break
        else:
            self.fail("Synthetic tie missing")
        a, b = ranked[k:k+2]
        self.assertLess(a, b)
        data["seen"][u, :] = 1
        data["seen"][u, ranked[:9]] = 0
        data["seen"][u, [a,b]] = 0
        data["pairs"] = np.ascontiguousarray(np.argwhere(data["seen"]), np.int32)
        for item, hit in ((a, 1), (b, 0)):
            data["queries"] = np.array([[u, item]], dtype=np.int32)
            for popular in (True, False):
                model = rank.Model(data, 88, .02, popular)
                for mode in rank._MODES:
                    r = model.score([11, 157, 159], 1, mode)
                    self.assertEqual(r["passed"], bool(hit))

    def test_training_and_validation(self):
        data = fixture(80, 46)
        model = rank.Model(data, 18, .07, True)
        samples = np.array([[0, 1, 2], [4, 9, 3], [50, 40, 41]], dtype=np.int32)
        model.train(np.tile(samples, (120, 1)))
        hits = model.score([46], 1, "matrix")["pass_count"]
        for mode in rank._MODES:
            self.assertFalse(model.score([4, 16, 46], hits+1, mode)["passed"])
            self.assertTrue(model.score([4, 16, 46], hits, mode)["passed"])
        with self.assertRaises(ValueError):
            model.train(samples[:, ::-1])
        with self.assertRaises(ValueError):
            model.score([16, 4, 46], 1, "nested")
        with self.assertRaises(ValueError):
            model.train(np.array([[0, 1, 46]], dtype=np.int32))
        model.close()
        with self.assertRaises(RuntimeError):
            model.train(samples)


if __name__ == "__main__":
    unittest.main()
