"""Deterministic checks for the same-grid evaluation runner."""

import unittest
from collections import Counter
import numpy as np
import torch
import live


class TestRunner(unittest.TestCase):
    def test_split(self):
        for d in (0, 1):
            y = np.repeat(np.arange(100 * (1 + d)), 500 if d == 0 else 120)
            parts, key = live.split(y, d)
            self.assertEqual(list(map(len, parts)), [12000, 6000, 2000])
            self.assertEqual(len(np.unique(np.concatenate(parts))), 20000)
            self.assertEqual(len(key), 64)
            if d == 0:
                rng = np.random.default_rng(70261)
                past = np.concatenate(
                    [rng.permutation(np.flatnonzero(y == k))[:184] for k in range(100)]
                )
                self.assertFalse(np.intersect1d(np.concatenate(parts), past).size)

    def test_batches(self):
        a = live.batches(280)
        self.assertEqual(a.shape, (240, 64))
        self.assertEqual(np.unique(a.ravel()[:12000]).size, 12000)

    def test_order(self):
        trials = list(live.roster())
        self.assertEqual(len(set(trials)), 128)
        for task in live.TASKS:
            order = [arm for k, seed, arm in trials if task == k]
            for slot in range(4):
                self.assertEqual(Counter(order[slot::4]), Counter({a: 4 for a in live.ARMS}))
        self.assertEqual(live.schedule({"start": 210}, "stride"), [210, 230, 240])
        self.assertEqual(live.schedule({"start": 240}, "tail"), [240])

    def test_stop(self):
        y = torch.zeros(6000, dtype=torch.long)
        x = torch.zeros(6000, 3)
        x[:, 1] = 1
        policy = dict(prefix=2048, cutoff=100)

        def visit():
            return live.evaluation(lambda z: z, (x, y), policy)

        y[:100] = 1
        self.assertEqual(visit()["images"], 2048)
        y[100] = 1
        self.assertEqual(visit()["stages"], [101, 101])
        self.assertEqual(visit()["images"], 6000)
