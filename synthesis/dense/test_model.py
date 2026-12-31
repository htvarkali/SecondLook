"""Synthetic-only checks of the dense loader, initialization and proxy."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

import model


class ModelTests(unittest.TestCase):
    def test_train_only_scaling_and_first_duplicate_label(self):
        rows = np.zeros((21, 55), dtype=np.int16)
        rows[:20, 0] = np.arange(20)**2
        rows[:20, 10] = np.arange(20) % 2
        rows[:, -1] = 1
        rows[-1, -1] = 7
        train, dev, meta = model._split(rows, True, 4)
        second, test, repeated = model._split(rows, False, 4)
        self.assertEqual(meta, repeated)
        self.assertEqual(meta["cases"], 20)
        self.assertEqual(meta["train"], 12)
        self.assertTrue(torch.equal(train[0], second[0]))
        ids = np.random.default_rng(853410).permutation(20)
        x = torch.cat([train[0], dev[0], test[0]]).numpy()
        raw = rows[ids, 0]
        np.testing.assert_allclose(x[:, 0], (raw-raw[:12].mean())/raw[:12].std(), rtol=1e-6)
        np.testing.assert_array_equal(x[:, 10:], rows[ids, 10:54])
        self.assertTrue(np.isfinite(x).all())
        self.assertFalse(torch.cat([train[1], dev[1], test[1]]).any())

    def test_checksum_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "wrong.zip"
            bad.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "checksum"):
                model.dataset(bad, True)

    def test_proxy_matches_independent_prefix_without_changing_rng(self):
        seed, count = 37, 25000
        gen = torch.Generator().manual_seed(8)
        train = (torch.randn(count, 54, generator=gen), torch.arange(count) % 7)
        panel = (torch.randn(19, 54, generator=gen), torch.arange(19) % 7)
        state = torch.random.get_rng_state()
        net, opt, batches = model.prepare(seed, count, 0.03)
        self.assertEqual([m.out_features for m in net if isinstance(m, nn.Linear)], [1024,1024,7])
        self.assertEqual(opt.param_groups[0]["momentum"], 0.9)
        ids = np.random.default_rng(seed+421).permutation(count)[:184*128].reshape(184,128)
        np.testing.assert_array_equal(ids, batches.numpy())
        obtained = model.proxy(seed, train, panel)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(obtained.dtype, np.float32)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+9020000)
            small = nn.Sequential(nn.Linear(54, 64), nn.ReLU(), nn.Linear(64, 7))
            optimizer = torch.optim.Adam(small.parameters(), lr=.01, foreach=False)
            for indices in batches[:64]:
                model.update(small, optimizer, train, indices)
            logits = small(panel[0]).detach().numpy()
        truth = (np.arange(len(logits)), panel[1].numpy())
        expected = logits[truth].copy()
        logits[truth] = -np.inf
        np.testing.assert_array_equal(obtained, expected-logits.max(axis=1))


if __name__ == "__main__":
    unittest.main()
