"""Synthetic records only. No dataset, training, or measured files."""

import unittest
from copy import deepcopy

import numpy as np

if __package__:
    from .repartition import draw_panels
else:
    from repartition import draw_panels


def records():
    rows = []
    for cell, task in enumerate(("cifar10", "cifar10", "cifar100", "cifar100")):
        for i in range(16):
            row = dict(
                task=task,
                model=("plain", "residual")[cell % 2],
                seed=84000 + 1000 * cell + i,
                split_sha256=task,
                train_ce=list(range(17)),
            )
            for panel, offset in (("a", 0), ("b", 1000)):
                # One correct image per check, identical across all starts and models.
                x = np.zeros((17, 1000), dtype=np.uint8)
                for t in range(17):
                    index = (127 * t + 17) % 2000 - offset
                    if 0 <= index < 1000:
                        x[t, index] = 1
                row[panel + "_bits"] = [v.tobytes().hex() for v in np.packbits(x, axis=1)]
                row[panel + "_hits"] = x.sum(axis=1).tolist()
            rows.append(row)
    return rows


class TestRepartition(unittest.TestCase):
    def test_streams_against_independent_image_assignment(self):
        rows = records()[::-1]
        original = deepcopy(rows)
        streams = [np.random.Generator(np.random.PCG64(263119 + i)) for i in (0, 1)]
        samples = list(draw_panels(rows, 3))
        self.assertEqual(len(samples), 3)
        for output in samples:
            self.assertEqual(len(output), 64)
            expected = {}
            for task, m, rng in zip(("cifar10", "cifar100"), (100, 10), streams):
                assigned = set()
                for start in range(0, 1000, m):
                    block = [start + j + offset for offset in (0, 1000) for j in range(m)]
                    for j in rng.permutation(2 * m)[:m]:
                        assigned.add(block[j])
                self.assertEqual(len(assigned), 1000)
                expected[task] = [int((127 * t + 17) % 2000 in assigned) for t in range(17)]
            for raw, out in zip(rows, output):
                self.assertEqual(set(out), set(raw) - {"a_bits", "b_bits"})
                self.assertEqual(out["seed"], raw["seed"])
                self.assertEqual(out["train_ce"], raw["train_ce"])
                self.assertEqual(out["a_hits"], expected[raw["task"]])
                self.assertEqual(out["b_hits"], [1 - x for x in out["a_hits"]])
                self.assertTrue(all(type(x) is int for x in out["a_hits"] + out["b_hits"]))
        self.assertEqual(rows, original)
        self.assertEqual(samples, list(draw_panels(rows, 3)))
        self.assertNotEqual(samples[0], samples[1])
        self.assertNotEqual(samples[0], next(draw_panels(rows, 1, seed=8)))

    def test_balance_and_complement(self):
        rows = records()
        for row in rows:
            m = 100 if row["task"] == "cifar10" else 10
            for t in range(17):
                # Entire classes are correct in both pools. Counts cannot move.
                n = (t % (1 + 1000 // m)) * m
                code = "1" * n + "0" * (1000 - n)
                for panel in ("a", "b"):
                    row[panel + "_bits"][t] = f"{int(code, 2):0250x}"
                    row[panel + "_hits"][t] = n
        for output in draw_panels(rows, 2):
            for raw, new in zip(rows, output):
                self.assertEqual(raw["a_hits"], new["a_hits"])
                self.assertEqual(raw["b_hits"], new["b_hits"])

    def test_validation(self):
        rows = records()
        for draws, seed in [(0, 7), (True, 7), (1, -1), (1, 1.5)]:
            with self.assertRaises(ValueError):
                next(draw_panels(rows, draws, seed))
        with self.assertRaises(ValueError):
            next(draw_panels(rows[:-1]))
        for key, value in [
            ("seed", 84001),
            ("task", "other"),
            ("model", "residual"),
            ("split_sha256", "other"),
            ("a_hits", [0] * 17),
            ("b_bits", ["xx" * 125] * 17),
            ("a_bits", ["00"] * 17),
            ("b_hits", [0] * 16),
            ("a_bits", [" " * 250] * 17),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                next(draw_panels([dict(rows[0], **{key: value}), *rows[1:]]))


if __name__ == "__main__":
    unittest.main()
