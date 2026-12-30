"""All trajectory tests use only discarded pilot coordinates."""
import json
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.datasets import load_wine
import torch
from torch import nn

from diagnostics.policies.policy import _check
from extensions import training
from frontiers.transfer import experiment as ex


class WineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_fixed_partitions_and_standardization(self):
        x, y = load_wine(return_X_y=True)
        ids = ex.partitions(y)
        self.assertEqual([len(i) for i in ids], [106, 36, 36])
        np.testing.assert_array_equal(np.sort(np.concatenate(ids)), np.arange(len(y)))
        train = x[ids[0]]
        for i, (features, labels) in zip(ids, ex.panels()):
            expected = (x[i] - train.mean(axis=0)) / train.std(axis=0)
            np.testing.assert_allclose(features.numpy(), expected, rtol=1e-6, atol=1e-7)
            np.testing.assert_array_equal(labels.numpy(), y[i])
            self.assertEqual(features.dtype, torch.float32)

    def test_secondary_uses_only_synthetic_eligible_hits(self):
        dummy = torch.tensor([[5, 0, 0], [0, 3, 0], [1, 0, 0]]), torch.tensor([0, 1, 2])
        for split in ("pilot", "fit", "tune", "smoke"):
            self.assertIsNone(ex._secondary(None, None, split, 5))
        for split in ("test", "shift"):
            self.assertIsNone(ex._secondary(None, None, split, None))
            for hit in (0, 80):
                self.assertEqual(ex._secondary(nn.Identity(), dummy, split, hit), 2/3)

    def test_analytic_linear_prefix(self):
        # Independent softmax differentiation checks scaling, signs and feature order.
        rng = np.random.default_rng(988)
        x = rng.normal(size=(64, 13))
        y = np.arange(64) % 3
        model = nn.Linear(13, 3, bias=False).double()
        opt = torch.optim.SGD(model.parameters(), lr=.08, momentum=.9)
        opt.state[model.weight]["momentum_buffer"] = torch.ones_like(model.weight)
        expected, secants, features, state = [], [], [], []
        prev = None
        for s in (0, 5, 10):
            w = rng.normal(size=(3, 13))
            with torch.no_grad():
                model.weight.copy_(torch.from_numpy(w))
            prev = ex._observe(model, opt, torch.from_numpy(x), torch.from_numpy(y),
                               1.2, .75, prev, features, state, s)
            p = np.exp(x @ w.T)
            p /= p.sum(axis=1, keepdims=True)
            loss = -np.log(p[np.arange(64), y]).mean()
            g = (p - np.eye(3)[y]).T @ x / 64
            expected.extend([1.2, .75, loss, np.linalg.norm(g), np.linalg.norm(w)])
            if s:
                dw, dg = w - w0, g - g0
                norm = np.linalg.norm(dw)
                secants.extend([norm, np.linalg.norm(dg)/norm, np.sum(dw*dg)/norm**2])
            w0, g0 = w, g
        expected.extend(secants + [np.sqrt(39), 0., 0.])
        np.testing.assert_allclose(features, expected, rtol=1e-11, atol=1e-12)

    def test_seed_ranges(self):
        intervals = []
        for cell, split, delta in product(ex.CELLS, ex.SPLITS, (0, 10**9, 2*10**9)):
            k = 12 if split == "pilot" else 10000
            lo = ex.seed_of(cell, split, 0) + delta
            self.assertEqual(ex.seed_of(cell, split, k - 1) + delta, lo + k - 1)
            intervals.append((lo, lo + k))
        ranges = sorted(intervals)
        self.assertTrue(all(b <= c for (_, b), (c, _) in zip(ranges, ranges[1:])))
        for i in (-1, 12, True):
            with self.assertRaises(ValueError):
                ex.seed_of(ex.CELLS[0], "pilot", i)
        with self.assertRaises(ValueError):
            ex.seed_of(ex.CELLS[0], "other", 1)

    def test_first_hit_precedes_probe(self):
        cell = ex.CELLS[0]
        with patch.object(ex, "curvature", side_effect=AssertionError):
            r = ex.attempt(cell, "pilot", 4)
        self.assertEqual((r["hit"], r["stop"]), (10, 10))
        self.assertTrue(all(r[k] == [] for k in ("cheap", "control", "extra")))
        self.assertIsNone(r["secondary"])
        _check([r], cell, r["target"], set())

    def test_original_engine_matches_probes_and_monitoring(self):
        # Substitute only the network in the original image runner.
        data = tuple(z for pair in ex.panels()[:2] for z in pair)
        def model(*_):
            return nn.Sequential(nn.Linear(13, 64), nn.GELU(), nn.Linear(64, 32),
                                 nn.GELU(), nn.Linear(32, 3))

        for cell in ex.CELLS:
            before = torch.random.get_rng_state()
            r = ex.attempt(cell, "pilot", 0)
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            _check([r], cell, r["target"], set())
            self.assertEqual([len(r[k]) for k in ("cheap", "extra", "control")], [24, 4, 4])
            with patch.object(training, "network", model), torch.random.fork_rng(devices=[]):
                ref = training.attempt(cell, r["seed"], data, r["target"])
            for key in ref.keys() - {"seconds"}:
                self.assertEqual(r[key], ref[key], key)

    def test_miss_and_path_invariance(self):
        for cell in ex.CELLS:
            r = ex._record(cell, "pilot", 2, 2.)
            plain = ex._record(cell, "pilot", 2, 2., probes=False)
            self.assertEqual((r["hit"], r["stop"], len(r["accuracy"])), (None, 80, 17))
            self.assertEqual(r["accuracy"], plain["accuracy"])

    def test_pilot_rule(self):
        curves = json.loads((ex.HERE/"pilot.json").read_text())
        goals = json.loads((ex.HERE/"targets.json").read_text())
        for cell in ex.CELLS:
            values = np.asarray(curves[cell])
            self.assertEqual(values.shape, (12, 17))
            target = np.quantile(values.max(axis=1)/36, .25, method="lower")
            self.assertEqual(target, goals[cell])


if __name__ == "__main__":
    unittest.main()
