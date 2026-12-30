"""Synthetic paired schedules only. No training or data files."""
import csv
from io import StringIO
import unittest

import numpy as np

from . import analysis as a


def fixture():
    lock = {"tasks": {t: dict(rate=.006, pilot_ns=3_000_000, development_ns=1_100_000)
                      for t in a.TASKS}}
    rows = []
    for j, task in enumerate(a.TASKS):
        for i in range(a.N):
            for pos, arm in enumerate(a.ARMS):
                # Nine of 180 dense hits occur before the first Repaired check at 25.
                first = 30 if arm == "Original" else (20 if i < 9 else 25)
                grid = ([0, 80] if arm == "End" else
                        [0, 25, 80] if arm == "Repaired" else range(0, 81, 5))
                checks, hit, quality = [], None, None
                for step in grid:
                    correct = 400 if step >= first and i < 180 else 390
                    checks.append([step, correct])
                    if correct >= 400:
                        hit, quality = step, .7 if step > first else .8
                        break
                cheaper = arm == "Repaired"
                rows.append(dict(index=i, task=task, arm=arm, position=pos,
                                 seed=1000*j+i, lr=.003 if arm == "Original" else .006,
                                 elapsed_ns=950_000 if cheaper else 1_000_000,
                                 validation_ns=50_000 if cheaper else 150_000,
                                 hit=hit, holdout=quality, target=400, checks=checks,
                                 steps=step))
    return rows, lock


def extract(result):
    table = list(csv.DictReader(StringIO(result["contrasts.csv"])))
    return [r for r in table if r["primary_pass"]]


class TimingAnalysis(unittest.TestCase):
    def test_boundaries_and_failures_in_cost(self):
        rows, lock = fixture()
        result = a.render(reversed(rows), lock)
        summary = list(csv.DictReader(StringIO(result["summary.csv"])))
        self.assertEqual(len(summary), 16)
        self.assertAlmostEqual(float(summary[1]["ms_per_solve"]), 192/180)
        self.assertEqual(len(result["contrasts.csv"].splitlines()), 35)
        self.assertIn("criterion met across both tasks", result["REPORT.md"])
        for row in extract(result):
            self.assertEqual(row["primary_pass"], "True")
            self.assertEqual(row["reduction_pct"], "5.0")
            self.assertEqual(row["lower_pct"], "5.0")
            self.assertEqual(row["disagreement_pct"], "5.0")
            self.assertEqual(row["holdout_diff_common"], "-0.005")
            self.assertEqual(row["delayed"], "9")
            self.assertEqual(row["amortize_solves"], "21")

    def test_missed_hit_and_cost_charge(self):
        rows, lock = fixture()
        # Repaired skips a transient hit at 20, then finds no remaining hits.
        for r in rows:
            if r["task"] == "isolet" and r["index"] == 0 and r["arm"] in ("Repaired", "End"):
                r["hit"], r["holdout"], r["steps"] = None, None, 80
                r["checks"] = [[0, 390], [80, 390]]
        result = a.render(rows, lock)
        left, right = extract(result)
        self.assertEqual((left["primary_pass"], right["primary_pass"]), ("True", "False"))
        self.assertIn("criterion not met across both tasks", result["REPORT.md"])
        self.assertEqual((right["missed"], right["delayed"]), ("1", "8"))
        self.assertAlmostEqual(float(right["net_loss_charge_ns"]), 192_000_000/180)
        self.assertEqual(int(right["gain_numerator"]), 192_000_000*179-182_400_000*180)

    def test_zero_solves_suppress_interval_and_gate(self):
        rows, lock = fixture()
        for r in rows:
            r.update(hit=None, steps=80, holdout=None,
                     checks=[[t, 390] for t in ([0, 80] if r["arm"] == "End" else range(0, 81, 5))])
        for row in extract(a.render(rows, lock)):
            self.assertEqual(row["primary_pass"], "False")
            self.assertEqual(int(row["undefined"]), a.DRAWS)
            for key in ("reduction_pct", "lower_pct", "holdout_diff_common", "amortize_solves"):
                self.assertFalse(row[key])

    def test_percentile_rounding_and_suppression(self):
        ref = (np.full(10000, 10000), np.ones(10000, dtype=int))
        arm = (np.arange(1, 10001), np.ones(10000, dtype=int))
        self.assertEqual(a._interval(arm, ref), (1.24, 98.75, 0))
        arm[1][0] = 0
        self.assertEqual(a._interval(arm, ref), (None, None, 1))

    def test_block_integrity(self):
        rows, lock = fixture()
        for bad in (rows[:-1], rows+[rows[0]], [dict(rows[0], seed=9999)]+rows[1:],
                    [dict(rows[0], validation_ns=1_000_001)]+rows[1:]):
            with self.assertRaises(ValueError):
                a.render(bad, lock)
        rows[1]["checks"][0][1] -= 1
        with self.assertRaisesRegex(ValueError, "Mismatched progress"):
            a.render(rows, lock)
