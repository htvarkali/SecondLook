"""Synthetic paired trials only. No experiment files or training required."""

import json
import unittest

import numpy as np

if __package__:
    from .analysis import analyze
else:
    from analysis import analyze

MS = 1_000_000
CALIBRATION = {"noisy100": 1600 * MS, "tiny200": 0}


def fixture(hits=16):
    return [
        {
            "task": task,
            "seed": base + start,
            "arm": arm,
            "wall_ns": (95 if arm == "screen" else 100) * MS,
            "setup_ns": MS,
            "update_ns": 10 * MS,
            "validation_ns": 15 * MS,
            "solved": start < hits,
            "stop": 240,
            "secondary": 700,
            "images": 10,
            "checks": [{}, {}],
        }
        for task, base in [("noisy100", 281000), ("tiny200", 282000)]
        for start in range(16)
        for arm in ("tail", "screen", "twin", "stride")
    ]


class AnalysisTests(unittest.TestCase):
    def test_exact_thresholds_and_calibration(self):
        rows = fixture(8)
        summary, report = analyze(rows, CALIBRATION)
        self.assertEqual((summary, report), analyze(rows[::-1], CALIBRATION))
        self.assertTrue(summary["passed"])
        self.assertIn("2 of 2", report)
        cell = summary["cells"][0]
        arm = cell["arms"]["screen"]
        self.assertEqual((arm["images"], arm["checks"], arm["updates"]), (160, 32, 3840))
        self.assertEqual(arm["ms_per_solve"], 190)  # includes the eight failures
        self.assertEqual(arm["with_calibration_ms_per_solve"], 390)
        avg = cell["comparisons"]["average"]
        self.assertEqual(avg["reference_with_calibration_ms_per_solve"], 400)
        self.assertEqual(avg["savings_pct"], 5)
        self.assertEqual(avg["with_calibration_savings_pct"], 2.5)
        self.assertEqual(avg["bootstrap"]["lower_pct"], 5)
        self.assertEqual(avg["median_delta_ms"], -5)
        rows[1]["wall_ns"] += 1
        failed, _ = analyze(rows, CALIBRATION)
        self.assertFalse(failed["passed"])
        self.assertFalse(failed["cells"][0]["gate"]["at_least_five_pct"])
        self.assertTrue(failed["cells"][1]["passed"])

    def test_control_tolerance_and_minimum_solves(self):
        rows = fixture(7)
        for r in rows:
            if r["arm"] == "tail":
                r["wall_ns"] = 110 * MS
        rows[0]["wall_ns"] += 1
        summary, _ = analyze(rows, CALIBRATION)
        a, b = summary["cells"]
        self.assertFalse(a["gate"]["timing_control"])
        self.assertTrue(b["gate"]["timing_control"])
        self.assertFalse(b["gate"]["eight_tail_hits"])
        self.assertFalse(b["passed"])

    def test_reproduce_order_statistics_and_zero_solves(self):
        rows = fixture(4)
        for r in rows:
            i = r["seed"] % 100
            if r["arm"] == "screen":
                r["wall_ns"] = (80 + i * i) * MS
            elif r["arm"] == "twin":
                r["wall_ns"] += 1
        summary, _ = analyze(rows, CALIBRATION)
        for seed, cell in zip((80123, 80124), summary["cells"], strict=True):
            draws = np.random.Generator(np.random.PCG64(seed)).integers(0, 16, size=(20_000, 16))
            invalid = draws.min(axis=1) >= 4
            values = 100 * (1 - ((80 + draws**2).mean(axis=1) * MS) / (100 * MS + 0.5))
            values[invalid] = -np.inf
            ordered = np.sort(values)
            boot = cell["comparisons"]["average"]["bootstrap"]
            self.assertEqual(boot["invalid"], int(invalid.sum()))
            self.assertAlmostEqual(boot["lower_pct"], ordered[249])
            self.assertAlmostEqual(boot["upper_pct"], ordered[19749])

    def test_undefined_draws_and_json(self):
        rows = fixture(0)
        for r in rows:
            if r["arm"] == "stride":
                r["solved"] = True
        summary, _ = analyze(rows, CALIBRATION)
        json.dumps(summary, allow_nan=False)
        cell = summary["cells"][0]
        self.assertFalse(cell["gate"]["positive_lower"])
        avg = cell["comparisons"]["average"]
        self.assertIsNone(avg["savings_pct"])
        self.assertIsNone(avg["bootstrap"]["upper_pct"])
        self.assertEqual(avg["bootstrap"]["both_zero"], 20_000)
        self.assertEqual(cell["comparisons"]["stride"]["bootstrap"]["screen_zero_only"], 20_000)

    def test_paired_outcomes_and_fidelity(self):
        rows = fixture(15)
        for r in rows:
            i = r["seed"] % 100
            if r["arm"] == "stride":
                r["solved"] = i != 0
            if (i == 1 and r["arm"] != "stride") or (i == 2 and r["arm"] == "stride"):
                r["stop"] = 230
            if r["seed"] == 281015 and r["arm"] == "twin":
                r["secondary"] += 1  # even on a failure
        summary, _ = analyze(rows, CALIBRATION)
        a, b = summary["cells"]
        self.assertFalse(a["gate"]["matches_both_controls"])
        self.assertTrue(b["passed"])
        p = a["vs_tail"]["stride"]
        self.assertEqual(
            tuple(p[k] for k in ("lost", "gained", "common", "delayed", "earlier")),
            (1, 1, 14, 1, 1),
        )
        self.assertEqual(p, a["comparisons"]["stride"]["paired"])

    def test_unequal_denominators_and_strict_lower_bound(self):
        rows = fixture()
        for row in rows:
            if row["task"] == "noisy100" and row["arm"] == "stride":
                row["solved"] = row["seed"] < 281008
            if row["task"] == "tiny200" and row["arm"] == "screen":
                row["wall_ns"] = (40 if row["seed"] < 282002 else 100) * MS
        summary, _ = analyze(rows, CALIBRATION)
        a, b = summary["cells"]
        self.assertEqual(a["vs_tail"]["stride"]["lost"], 8)
        stride = a["comparisons"]["stride"]
        self.assertEqual(stride["paired"]["gained"], 8)
        self.assertEqual(stride["savings_pct"], 52.5)
        self.assertEqual(stride["with_calibration_savings_pct"], 51.25)
        self.assertTrue(a["passed"])
        self.assertEqual(b["comparisons"]["average"]["bootstrap"]["lower_pct"], 0)
        self.assertTrue(b["gate"]["at_least_five_pct"])
        self.assertFalse(b["gate"]["positive_lower"])
        self.assertFalse(summary["passed"])

    def test_incomplete_or_malformed(self):
        rows = fixture()
        for invalid in [rows[:-1], rows + [rows[0]]]:
            with self.assertRaises(ValueError):
                analyze(invalid, CALIBRATION)
        for bad in [
            {"seed": 282000},
            {"secondary": 2001},
            {"wall_ns": 10},
            {"solved": False, "stop": 130},
            {"solved": 1},
            {"stop": 123},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze([rows[0] | bad, *rows[1:]], CALIBRATION)
        with self.assertRaises(ValueError):
            analyze(rows, {"noisy100": 0})


if __name__ == "__main__":
    unittest.main()
