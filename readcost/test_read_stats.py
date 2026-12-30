"""Synthetic tests of paired seed resampling, timing and fidelity gates."""

import json
import unittest

import numpy as np
from read_stats import ARMS, CONTRASTS, MS, PRIMARY, STARTS, TASKS, analyze


def records(successes=24, joint=95):
    rows = []
    for m, (model, n) in enumerate(STARTS.items()):
        for d, task in enumerate(TASKS):
            for i in range(n):
                solved = i < successes
                step = 140 if solved else 240
                for arm in ARMS:
                    rows.append(
                        {
                            "model": model,
                            "task": task,
                            "seed": 481000 + 10000 * m + 1000 * d + i,
                            "arm": arm,
                            "solved": solved,
                            "stop": step,
                            "wall_ns": (joint if arm == "joint" else 100) * MS,
                            "audit_ns": 12 * MS,
                            "images": 6000,
                            "secondary": 125 if solved else 75,
                            "checks": [
                                {
                                    "step": step,
                                    "images": 6000,
                                    "stages": [12] if arm == "full" else [4, 12],
                                }
                            ],
                        }
                    )
    return rows


def result(rows, ok=True):
    return analyze(rows, {"passed": ok})[0]


class ReadStatsTest(unittest.TestCase):
    def test_exact_gate_and_charged_failures(self):
        summary = result(records(12))
        json.dumps(summary, allow_nan=False)
        self.assertTrue(summary["passed"])
        cell = summary["cells"][0]
        stats = cell["arms"]["joint"]
        self.assertEqual(stats["solves"], 12)
        self.assertEqual(stats["ms_per_solve"], 190)
        self.assertEqual(stats["audit_ns"], 12 * 24 * MS)
        self.assertEqual(stats["updates"], 12 * (140 + 240))
        self.assertEqual(stats["reads"], 48)
        self.assertEqual(stats["images"], 24 * 6000)
        self.assertEqual(cell["comparisons"][PRIMARY]["savings_pct"], 5)
        self.assertEqual(len(cell["leave_block_out"]), 6)
        self.assertEqual(cell["leave_block_out"][0]["savings_pct"], 5)
        self.assertFalse(result(records(11))["passed"])
        self.assertFalse(result(records(joint=96))["passed"])
        self.assertFalse(result(records(), False)["passed"])

    def test_fidelity_and_exploratory_cells(self):
        rows = records(joint=70)
        for row in rows:
            if row["arm"] == "joint" and row["model"] == "residual":
                row["wall_ns"] *= 10
                row["secondary"] += 1
        first = {r["arm"]: r for r in rows[:4]}
        first["fixed"]["stop"] = 150
        first["fixed"]["checks"][0]["step"] = 150
        first["adaptive"]["solved"] = False
        first["adaptive"]["stop"] = 240
        first["adaptive"]["checks"][0]["step"] = 240
        info = result(rows)
        self.assertTrue(info["passed"])
        self.assertIsNone(info["cells"][-1]["passed"])
        outcomes = info["cells"][0]["outcomes"]
        self.assertEqual(outcomes["fixed vs full"]["delayed"], 1)
        self.assertEqual(outcomes["joint vs adaptive"]["gained"], 1)
        self.assertEqual(outcomes["adaptive vs full"]["lost"], 1)
        first["joint"]["secondary"] += 1
        self.assertFalse(result(rows)["passed"])
        first["joint"]["secondary"] -= 1
        first["joint"]["stop"] = 150
        first["joint"]["checks"][0]["step"] = 150
        self.assertFalse(result(rows)["passed"])

    def test_shared_draws_order_stats_and_time_blocks(self):
        rows = records()
        for row in rows:
            row["wall_ns"] += row["seed"] % 1000 * MS + int(row["arm"] == "full")
        data = result(rows[::-1])
        for cell, seed, n in zip(
            data["cells"], (51100, 51101, 51110, 51111), (24, 24, 8, 8), strict=True
        ):
            self.assertEqual(cell["bootstrap_seed"], seed)
            self.assertEqual(set(cell["comparisons"]), {f"{a} vs {b}" for a, b in CONTRASTS})
            indexes = np.random.default_rng(seed).integers(n, size=(20000, n))
            times = indexes.sum(axis=1) * MS
            ref = n * (100 * MS + 1) + times
            candidate = n * 95 * MS + times
            ordered = np.sort(100 * (1 - candidate / ref))
            c = cell["comparisons"][PRIMARY]
            self.assertAlmostEqual(c["bootstrap"]["lower_pct"], ordered[249])
            self.assertAlmostEqual(c["bootstrap"]["upper_pct"], ordered[19749])
            self.assertAlmostEqual(c["median_delta_ms"], -5.000001)
            x = sum(range(4, n)) * MS
            self.assertAlmostEqual(
                cell["leave_block_out"][0]["savings_pct"],
                100 * (1 - ((n - 4) * 95 * MS + x) / ((n - 4) * (100 * MS + 1) + x)),
            )

    def test_positive_mean_insufficient(self):
        rows = records(joint=75)
        rows[3]["wall_ns"] = 500 * MS
        data = result(rows)
        self.assertFalse(data["passed"])
        comp = data["cells"][0]["comparisons"][PRIMARY]
        self.assertTrue(comp["at_least_five_pct"])
        self.assertFalse(comp["positive_lower"])

    def test_undefined_and_incomplete_inputs(self):
        data, md = analyze(records(0), {"passed": True})
        json.dumps(data, allow_nan=False)
        self.assertFalse(data["passed"])
        self.assertIn("−∞", md)
        self.assertIsNone(data["cells"][0]["leave_block_out"][0]["savings_pct"])
        c = data["cells"][0]["comparisons"][PRIMARY]
        self.assertEqual(c["bootstrap"]["both_zero"], 20000)
        self.assertIsNone(c["savings_pct"])
        rows = records()
        for invalid in [
            rows[:-1],
            rows + rows[:1],
            [dict(rows[0], wall_ns=True)] + rows[1:],
            [dict(rows[0], solved=False)] + rows[1:],
            [dict(rows[0], images=600)] + rows[1:],
        ]:
            with self.assertRaises(ValueError):
                result(invalid)
        with self.assertRaises(ValueError):
            analyze(rows, {})
