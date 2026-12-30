"""Synthetic folds only. Exercise target, price, failure and leakage handling."""

import json
import unittest
from copy import deepcopy

from transfer import METHODS, _fold, aggregate, transfer_report


def _hits(t, target=300):
    return [target if j == t else target - 1 for j in range(17)]


def _fixture():
    rows = []
    for task, target in (("cifar10", 300), ("cifar100", 80)):
        for model in ("plain", "residual"):
            for i in range(16):
                rows.append(
                    {
                        "task": task,
                        "model": model,
                        "seed": i,
                        "a_hits": _hits(15 if i < 8 else 16, target),
                        "b_hits": _hits([15, 16, 0, None][i % 4], target),
                        "update_ns": [1_000_000] * 16,
                        "a_ns": [1_000_000] * 17,
                    }
                )
    return rows


class TransferTests(unittest.TestCase):
    def test_separate_fold_masks_and_paired_totals(self):
        rows = _fixture()
        folds, md = transfer_report(reversed(rows))
        self.assertEqual(len(folds), 64)
        json.dumps(folds, allow_nan=False)
        self.assertIn("Exploratory", md)
        self.assertIn("CIFAR100 residual", md)
        for fold in folds:
            seed = fold["seed"]
            self.assertEqual(set(fold["train_seeds"]), set(range(16)) - {seed})
            self.assertEqual(fold["target"], 300 if fold["task"] == "cifar10" else 80)
            d = fold["decisions"]
            self.assertEqual(set(d), set(METHODS))
            self.assertEqual(d["actual"]["steps"], [0, 15, 16])
            self.assertEqual(d["actual"], d["support"])
            self.assertEqual(d["actual"], d["periodic"])
            # With 7 early hits, 8 later, persistence favors endpoints.
            # With 8 early hits, 7 later, it retains the earlier visit.
            other = "end" if seed < 8 else "actual"
            self.assertEqual(d["persistent"], d[other])
            self.assertEqual(d["two"]["steps"], list(range(0, 17, 2)))
            self.assertEqual(d["four"]["steps"], [0, 4, 8, 12, 16])
            if seed % 4 == 2:
                self.assertTrue(all(r["work_ns"] == 1_000_000 for r in d.values()))
                self.assertTrue(all(r["detected"] for r in d.values()))

        totals = aggregate(folds[:16])
        self.assertEqual(totals["actual"]["detections"], 12)
        self.assertEqual(totals["dense"]["detections"], 12)
        self.assertEqual(totals["end"]["detections"], 8)
        self.assertEqual(totals["persistent"]["full_only"], 2)
        self.assertEqual(totals["persistent"]["other_only"], 0)
        # Each group of four includes one paid-through-horizon failure.
        self.assertEqual(totals["actual"]["work_ns"], 4 * (17 + 19 + 1 + 19) * 1_000_000)
        self.assertEqual(totals["actual"]["cost_ns"], totals["actual"]["work_ns"] / 12)

    def test_prices_and_split_isolation(self):
        held, *train = _fixture()[:16]
        for i, row in enumerate(train):
            row["update_ns"] = [5, 6] * 8
            row["a_ns"] = [3] * 17 if i < 7 else [20] * 17
        train[7]["a_ns"] = [3] * 8 + [19] * 9
        original = _fold(train, held)
        self.assertEqual(original["check_ns"], 19)
        self.assertEqual(original["interval_ns"], 6)
        held["a_hits"] = [1000] * 17
        held["a_ns"] = [1] * 17
        held["update_ns"] = [2] * 16
        for row in train:
            row["b_hits"] = [1000] * 17
        self.assertEqual(original, _fold(train, held))
        changed = deepcopy(held)
        changed["b_hits"] = _hits(0)
        after = _fold(train, changed)
        for key in METHODS:
            self.assertEqual(original["decisions"][key]["mask"], after["decisions"][key]["mask"])
            self.assertEqual(after["decisions"][key]["work_ns"], 19)

    def test_no_training_or_scoring_hits(self):
        held, *train = _fixture()[:16]
        for row in train:
            row["a_hits"] = _hits(None)
        held["b_hits"] = _hits(None)
        fold = _fold(train, held)
        self.assertTrue(fold["fallback"])
        self.assertEqual(fold["fit_detections"], 0)
        self.assertIsNone(fold["held_first_hit"])
        for key in ("actual", "persistent", "periodic", "support"):
            self.assertEqual(fold["decisions"][key], fold["decisions"]["end"])
        totals = aggregate([fold])
        self.assertEqual(totals["dense"]["work_ns"], 33_000_000)
        self.assertEqual(totals["actual"]["work_ns"], 18_000_000)
        self.assertTrue(all(x["cost_ns"] is None for x in totals.values()))

    def test_missing_or_duplicate_seed(self):
        rows = _fixture()
        with self.assertRaises(ValueError):
            transfer_report(rows[:-1])
        rows[1]["seed"] = rows[0]["seed"]
        with self.assertRaises(ValueError):
            transfer_report(rows)
