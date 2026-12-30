"""Synthetic checks only. No device access, data download or training."""

import json
import random
import unittest

import numpy as np

if __package__:
    from .analyze import ARMS, CELLS, analyze
else:
    from analyze import ARMS, CELLS, analyze


def rows():
    return [
        {
            "arm": arm,
            "task": d,
            "model": m,
            "seed": 196000 + 1000 * i + j,
            "stop": 160,
            "solved": True,
            "secondary": 700,
            "wall_ns": 95_000_000 if arm == "multi" else 100_000_000,
            "setup_ns": 10_000_000,
            "validation_ns": 20_000_000,
            "images": 7654,
            "checks": [{}] * 16,
        }
        for i, (d, m) in enumerate(CELLS)
        for j in range(16)
        for arm in ARMS
    ]


def cell_data():
    return {(r["seed"], r["arm"]): r for r in rows()}


class TestAnalysis(unittest.TestCase):
    def test_exact_five_and_pairing(self):
        records = rows()
        summary, report = analyze(records)
        self.assertTrue(summary["passed"])
        self.assertIn("4 of 4", report)
        self.assertEqual([c["bootstrap_seed"] for c in summary["cells"]], list(range(92873, 92877)))
        one = summary["cells"][0]
        self.assertAlmostEqual(one["comparisons"]["average"]["bootstrap"]["lower_pct"], 5)
        self.assertEqual(one["comparisons"]["dense"]["median_delta_ms"], -5)
        self.assertEqual(one["arms"]["multi"]["images"], 16 * 7654)
        self.assertEqual(one["arms"]["multi"]["checks"], 256)
        self.assertEqual(one["arms"]["multi"]["setup_ms"], 160)
        random.Random(122).shuffle(records)
        self.assertEqual(analyze(records), (summary, report))
        for row in records:
            if row["arm"] == "multi":
                row["wall_ns"] += 1
        self.assertFalse(analyze(records)[0]["passed"])

    def test_no_hits_and_zero_reference(self):
        records = rows()
        for row in records:
            if row["arm"] != "one":
                row["solved"] = False
        summary, report = analyze(records)
        json.dumps(summary, allow_nan=False)
        self.assertFalse(summary["passed"])
        cell = summary["cells"][0]
        self.assertIsNone(cell["fastest_fixed"])
        self.assertIsNone(cell["arms"]["multi"]["ms_per_solve"])
        self.assertEqual(cell["comparisons"]["one"]["bootstrap"]["multi_zero_only"], 20_000)
        b = cell["comparisons"]["average"]["bootstrap"]
        self.assertEqual(b["both_zero"], 20_000)
        self.assertIsNone(b["lower_pct"])
        self.assertIn("−∞", report)
        for row in records:
            if row["arm"] == "multi":
                row["solved"] = True
        summary, report = analyze(records)
        av = summary["cells"][3]["comparisons"]["average"]
        self.assertEqual(av["bootstrap"]["reference_zero_only"], 20000)
        self.assertIsNone(av["savings_pct"])
        self.assertIsNone(av["cost_ratio"])

    def test_failures_and_secondary(self):
        data = cell_data()
        # Same stop and same final accuracy but a different validation decision.
        data[196000, "multi"]["solved"] = False
        data[196001, "multi"].update(stop=110, secondary=740)
        data[196002, "tail"].update(stop=130, secondary=680)
        data[196003, "tail"].update(solved=False)
        data[196004, "multi"].update(secondary=720)
        summary, _ = analyze(list(data.values()))
        c = summary["cells"][0]
        self.assertFalse(c["gate"]["identical_stops_and_secondary"])
        self.assertAlmostEqual(c["arms"]["multi"]["ms_per_solve"], 95 * 16 / 15)
        p = c["comparisons"]["tail"]["paired"]
        self.assertEqual(
            [
                p[x]
                for x in (
                    "lost",
                    "gained",
                    "common",
                    "earlier",
                    "delayed",
                    "same_stop_secondary_changed",
                )
            ],
            [1, 1, 14, 1, 1, 1],
        )
        self.assertAlmostEqual(p["secondary_delta_pp"], 100 * 80 / (14 * 2000))

    def test_ratio_of_totals_and_invalid_draws(self):
        data = cell_data()
        for i in range(16):
            for arm in ARMS:
                data[196000 + i, arm].update(solved=i < 2, wall_ns=(100 + i) * 1_000_000)
            data[196000 + i, "multi"]["wall_ns"] = (50 + i * 3) * 1_000_000
            data[196000 + i, "twin"]["wall_ns"] = (98 + i) * 1_000_000
            data[196000 + i, "period"]["wall_ns"] = 60_000_000
        summary, _ = analyze(list(data.values()))
        c = summary["cells"][0]
        av = c["comparisons"]["average"]
        self.assertEqual(c["fastest_fixed"], "period")
        expected = (50 + 7.5 * 3) / (99 + 7.5)
        self.assertAlmostEqual(av["cost_ratio"], expected)
        draws = np.random.Generator(np.random.PCG64(92873)).integers(0, 16, size=(20000, 16))
        invalid = np.count_nonzero(draws.min(axis=1) > 1)
        self.assertEqual(av["bootstrap"]["invalid"], invalid)
        self.assertIsNone(av["bootstrap"]["lower_pct"])
        times = draws.sum(axis=1)
        savings = 100 * (1 - (16 * 50 + 3 * times) / (16 * 99 + times))
        savings[draws.min(axis=1) > 1] = -np.inf
        self.assertAlmostEqual(av["bootstrap"]["upper_pct"], np.sort(savings)[19874])
        self.assertFalse(c["gate"]["positive_lower"])

    def test_twin_trigger_is_inclusive(self):
        records = rows()
        for r in records:
            if r["arm"] == "dense":
                r["wall_ns"] = 110_000_000
        summary, _ = analyze(records)
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["cells"][1]["noise"]["dense_over_twin_pct"], 10)
        next(r for r in records if r["arm"] == "dense")["wall_ns"] += 1
        self.assertFalse(analyze(records)[0]["passed"])

    def test_invalid_receipts(self):
        data = rows()
        for changes in (
            {"seed": -1},
            {"solved": 1},
            {"secondary": 2001},
            {"wall_ns": 1},
            {"stop": 70, "solved": False},
            {"stop": 14},
            {"task": "unknown"},
        ):
            with self.assertRaises(ValueError):
                analyze([dict(data[0], **changes), *data[1:]])
        for broken in [data[:-1], data + [data[0]]]:
            with self.assertRaises(ValueError):
                analyze(broken)


if __name__ == "__main__":
    unittest.main()
