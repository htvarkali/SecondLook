"""Small CPU-only checks. No archives, accelerator or network required."""

import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np
import torch

import run_transfer as lab


class TestTransfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_partition(self):
        labels = np.tile(np.arange(10), 5000)
        parts = lab.split(labels)
        generator = np.random.default_rng(70261)
        ids = np.array([generator.permutation(np.flatnonzero(labels == i)) for i in range(10)])
        all_used = np.concatenate([ids[:, :1840].ravel(), *parts, ids[:, 4340:4940].ravel()])
        self.assertEqual(len(np.unique(all_used)), 49400)
        for part, n in zip(parts, [18000, 6000, 1000], strict=True):
            np.testing.assert_array_equal(np.bincount(labels[part]), [n // 10] * 10)
        with self.assertRaises(ValueError):
            lab.split(labels[:-1])

    def test_balance(self):
        for seed in lab.SEEDS:
            for schedule in (lab.STEPS, lab.SPARSE):
                rows = [lab.modes(seed, step) for step in schedule]
                for column in zip(*rows, strict=True):
                    self.assertEqual(Counter(column), Counter(lab.MODES * (len(schedule) // 5)))
            pairs = Counter((a, b) for row in [lab.modes(seed, s) for s in lab.STEPS]
                            for a, b in zip(row, row[1:]))
            self.assertEqual(len(pairs), 20)
            self.assertEqual(set(pairs.values()), {2})

    def test_forced_paths(self):
        seed, step = lab.SEEDS[0], lab.STEPS[0]
        net = torch.nn.Identity()
        x = torch.randn(lab.N, 10)
        y = (x.argmax(1) + torch.arange(lab.N) % 2) % 10
        paths = [lab.measure(net, (x, y), mode, seed, step, "cpu")
                 for mode in lab.modes(seed, step)]
        direct = lab.verify_paths(paths, seed, step)
        self.assertEqual(direct["bits"], "aa" * (lab.N // 8))
        with self.assertRaises(ValueError):
            lab.verify_paths(paths[::-1], seed, step)
        # A swap of one right and one wrong answer preserves the count.
        bad = next(p for p in paths if p["mode"] == "deferred_reject")
        bits = np.unpackbits(np.frombuffer(bytes.fromhex(bad["bits"]), np.uint8))
        bits[[bits.argmin(), bits.argmax()]] = [1, 0]
        bad["bits"] = lab.packed(bits)
        with self.assertRaises(ArithmeticError):
            lab.verify_paths(paths, seed, step)
        x[-1, -1] = float("inf")
        with self.assertRaises(ArithmeticError):
            lab.measure(net, (x, y), "direct", seed, step, "cpu")

    def test_tiny_trajectory(self):
        torch.manual_seed(0)
        data = tuple((torch.randn(n, 3, 32, 32), torch.arange(n) % 10) for n in (8, 24, 8))
        with patch.multiple(lab, N=24, LOOK=8, STEPS=(1, 2), TARGET=0, BATCH=4):
            row = lab.attempt(lab.SEEDS[0], data, "cpu")
            self.assertEqual([c["step"] for c in row["checks"]], [1, 2])
            charged = row["setup_ns"]
            for c in row["checks"]:
                charged += c["update_ns"] + c["secondary_ns"] + sum(p["ns"] for p in c["paths"])
            self.assertGreater(row["wall_ns"], charged)
            data[0][0].fill_(float("nan"))
            with self.assertRaises(ArithmeticError):
                lab.attempt(lab.SEEDS[0], data, "cpu")


if __name__ == "__main__":
    unittest.main()
