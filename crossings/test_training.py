"""Independent protocol checks. All labels, logits, clocks and trajectories are synthetic."""

import unittest
from hashlib import sha256
from unittest.mock import patch

import numpy as np
import torch

import collect
import training
from event_report import event_report


class DesignTest(unittest.TestCase):
    def test_rotated_order_and_seed_identity(self):
        cells = [
            ("cifar10", "plain", 84000),
            ("cifar10", "residual", 85000),
            ("cifar100", "plain", 86000),
            ("cifar100", "residual", 87000),
        ]
        expected = []
        for rep in range(16):
            expected.extend((task, model, base + rep) for task, model, base in cells)
            cells = cells[1:] + cells[:1]
        self.assertEqual(list(training.plan()), expected)
        self.assertEqual(len(set(expected)), 64)

    def test_partition_matches_one_rng_in_class_order(self):
        for classes in (10, 100):
            y = np.arange(50000) % classes
            a, b, train, digest = training.partition(y, classes)
            rng = np.random.Generator(np.random.PCG64(70261))
            # The synthetic label c occurs at indices c, c+C, c+2C, ...
            table = np.array(
                [c + classes * rng.permutation(50000 // classes) for c in range(classes)]
            )
            for ids, begin, end in ((a, 0, 1000), (b, 1000, 2000), (train, 2000, 5200)):
                expected = table[:, begin // classes : end // classes].ravel()
                np.testing.assert_array_equal(ids, expected)
            joined = np.concatenate((a, b, train))
            self.assertEqual(np.unique(joined).size, 5200)
            self.assertEqual(sha256(joined.astype("<i8").tobytes()).hexdigest(), digest)
            y[0] = 1
            with self.assertRaises(ValueError):
                training.partition(y, classes)

    def test_three_complete_epochs_and_partial_fourth(self):
        for seed in (84000, 87015):
            order = training.batches(seed, "cpu")
            self.assertEqual(tuple(order.shape), (160, 64))
            rng = np.random.Generator(np.random.PCG64(seed))
            expected = np.concatenate([rng.permutation(3200) for _ in range(4)])[:10240]
            np.testing.assert_array_equal(order.numpy().ravel(), expected)

    def test_scaling_and_split_order(self):
        pixels = np.broadcast_to(np.array([0, 127, 255], np.uint8), (50000, 3))
        labels = np.arange(50000) % 100
        with patch.object(training, "load", return_value=(pixels, labels)):
            data = training.prepare("cifar100", None, "cpu")
        for (x, y), size in ((data.a, 1000), (data.b, 1000), (data.train, 3200)):
            self.assertEqual(x.dtype, torch.float32)
            np.testing.assert_allclose(x[0].numpy(), [-1, -1 / 255, 1], atol=1e-7)
            np.testing.assert_array_equal(y.numpy(), np.repeat(np.arange(100), size // 100))

    def test_architectures_without_optimizer_or_forward_pass(self):
        with torch.random.fork_rng(devices=[]):
            for model, widths in (("plain", []), ("residual", [32, 64])):
                net = training.network(model, 100)
                stems = [m for m in net if isinstance(m, torch.nn.Conv2d)]
                self.assertEqual([m.out_channels for m in stems], [24, 32, 64])
                self.assertTrue(all(m.stride == (2, 2) for m in stems))
                blocks = [m for m in net if isinstance(m, training.Residual)]
                self.assertEqual([b.branch[0].out_channels for b in blocks], widths)
                for b in blocks:
                    self.assertEqual(
                        [type(m) for m in b.branch],
                        [torch.nn.Conv2d, torch.nn.ReLU, torch.nn.Conv2d],
                    )
                    self.assertTrue(all(m.stride == (1, 1) for m in (b.branch[0], b.branch[2])))
                self.assertEqual(net[-3].kernel_size, 2)
                self.assertEqual((net[-1].in_features, net[-1].out_features), (256, 100))
                self.assertTrue(all(p.dtype == torch.float32 for p in net.parameters()))


class ObservationTest(unittest.TestCase):
    def test_inference_chunks_and_bit_order(self):
        # Non-palindromic byte patterns at both ends and across the chunk boundary.
        correct = {0, 2, 7, 8, 510, 511, 512, 514, 518, 998}
        logits = torch.zeros(1000, 2)
        logits[list(correct), 1] = 1
        labels = torch.ones(1000, dtype=torch.long)
        chunks = []

        def identity(scores):
            self.assertTrue(torch.is_inference_mode_enabled())
            chunks.append(len(scores))
            return scores

        with patch.object(training, "perf_counter_ns", side_effect=(40, 51)):
            hits, raw, elapsed = training.evaluate(identity, (logits, labels), "cpu")
        self.assertEqual(chunks, [512, 488])
        self.assertEqual((hits, elapsed), (len(correct), 11))
        self.assertEqual(
            bytes.fromhex(raw),
            sum(1 << (999 - i) for i in correct).to_bytes(125, "big"),
        )

    def test_ce_weights_partial_chunk_and_rejects_nonfinite(self):
        logits = torch.zeros(3200, 2)
        logits[3072:, 0] = 3
        labels = torch.ones(3200, dtype=torch.long)
        ce, _ = training.evaluate(lambda x: x, (logits, labels), "cpu", loss=True)
        expected = (3072 * np.log(2) + 128 * np.logaddexp(0, 3)) / 3200
        self.assertAlmostEqual(ce, expected, places=6)
        logits[-1, 0] = float("nan")
        with self.assertRaises(ArithmeticError):
            training.evaluate(lambda x: x, (logits, labels), "cpu", loss=True)

    def test_record_identity_bits_and_clock_accounting(self):
        key = ("cifar10", "plain", 84000)
        row = {
            "task": key[0],
            "model": key[1],
            "seed": key[2],
            "split_sha256": "split",
            "update_ns": [1] * 16,
            "setup_ns": 1,
            "wall_ns": 68,
            "audit_ns": [1] * 17,
            "train_ce": [1.0] * 17,
        }
        for tag in ("a", "b"):
            row[tag + "_hits"] = [1] * 17
            row[tag + "_bits"] = ["80" + "00" * 124] * 17
            row[tag + "_ns"] = [1] * 17
        collect.validate(row, key, "split")
        corruptions = {
            "seed": 84001,
            "split_sha256": "other",
            "a_bits": ["80"] * 17,
            "b_bits": ["00" * 125] * 17,
            "a_hits": [1] * 16,
            "b_hits": [True] * 17,
            "update_ns": [1] * 17,
            "a_ns": [0] * 17,
            "b_ns": [True] * 17,
            "audit_ns": [1.5] * 17,
            "setup_ns": 0,
            "wall_ns": 67,
            "train_ce": [1.0] * 16 + [float("inf")],
        }
        for name, value in corruptions.items():
            with self.subTest(field=name), self.assertRaises(ValueError):
                collect.validate({**row, name: value}, key, "split")

    def test_event_oracle_uses_all_thresholds_and_one_frozen_pair(self):
        rng = np.random.default_rng(153)
        rows = []
        for task, model, seed in training.plan():
            a = rng.integers(0, 1001, 17)
            b = np.clip(a + rng.integers(-150, 151, 17), 0, 1000)
            rows.append(
                {
                    "task": task,
                    "model": model,
                    "seed": seed,
                    "a_hits": a.tolist(),
                    "b_hits": b.tolist(),
                    "train_ce": rng.integers(1, 20, 17).tolist(),
                }
            )
        records, _ = event_report(rows)
        source = {row["seed"]: row for row in rows}
        for record in records:
            row = source[record["seed"]]
            a, b, ce = (np.asarray(row[key]) for key in ("a_hits", "b_hits", "train_ce"))
            grid = np.arange(1, 1001)[:, None]
            hits = a >= grid
            changes = np.count_nonzero(np.diff(hits, axis=1), axis=1)
            k = int(changes.argmax()) + 1
            self.assertEqual(record["scan_k"], k)
            self.assertEqual(record["scan_a_changes"], changes[k - 1])
            self.assertEqual(record["scan_b_changes"], np.count_nonzero(np.diff(b >= k)))
            candidates = []
            for j in range(1, 16):
                midpoint = int(np.ceil((a[j] + a[j + 1]) / 2))
                if a[j] - a[j + 1] >= 10 and ce[j] > ce[j + 1] and hits[midpoint - 1].argmax() == j:
                    candidates.append((a[j + 1] - a[j], j, midpoint))
            if not candidates:
                self.assertIsNone(record["j"])
                self.assertFalse(record["confirmed"])
                continue
            _, j, k = min(candidates)
            self.assertEqual((record["j"], record["k"]), (j, k))
            self.assertEqual(
                record["confirmed"],
                bool(b[j] >= k > b[j + 1] and b[j] - b[j + 1] >= 10),
            )


if __name__ == "__main__":
    unittest.main()
