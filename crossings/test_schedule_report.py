"""Synthetic integration checks for complete-log diagnostics."""

import json
import unittest

from schedule_report import schedule_report


def fixture():
    # A has two equally large groups with transient and terminal hits. At
    # equal prices persistence ties endpoints with support. Only support
    # detects all actual rows. B never succeeds at a planned threshold.
    return [
        {
            "task": task,
            "model": model,
            "seed": seed,
            "a_hits": [0] * 15 + ([1000, 0] if seed < 8 else [0, 1000]),
            "b_hits": [0] * 17,
            "update_ns": [1_000_000, 1_000_001] * 8,
            "a_ns": [999_999 if seed < 8 else 1_000_000] * 17,
        }
        for task in ("cifar10", "cifar100")
        for model in ("plain", "residual")
        for seed in range(16)
    ]


class ScheduleReportTests(unittest.TestCase):
    def test_coverage_and_costs(self):
        records, md = schedule_report(fixture())
        json.dumps(records, allow_nan=False)
        keys = {(r["task"], r["model"], r["panel"], r["target"], r["price"]) for r in records}
        self.assertEqual(len(records), 120)
        self.assertEqual(len(keys), 120)
        self.assertEqual(sum(r["primary"] for r in records), 40)
        for r in records:
            timing = r["timing"]
            self.assertEqual(timing["interval_median_ns"], 1_000_000)
            self.assertEqual(timing["check_median_ns"], 1_000_000)
            self.assertEqual(timing["interval_count"], 256)
            self.assertEqual(timing["check_count"], 272)
            self.assertEqual(timing["interval_total_ns"], 2_000_001 * 128)
            self.assertEqual(timing["check_total_ns"], 1_999_999 * 136)
            x = r["analysis"]
            if r["panel"] == "B":
                self.assertIsNone(r["boundaries"])
                self.assertIsNone(x["winner"])
                self.assertIsNone(x["immediate_certified"])
            elif r["price"] == "measured":
                self.assertEqual(x["persistent"]["lost"], 8)
                self.assertEqual(x["persistent_ties"], 2)
                self.assertEqual(x["persistent_oracle"], x["winner"])
                self.assertEqual(x["winner"]["cost"], 18_000_000)
                self.assertEqual(r["boundaries"]["persistent"], [1, 1])
                self.assertIsNone(r["boundaries"]["actual"])
        self.assertIn("| measured | 12 | 12 | 12 | 0 | 0 | 12 | 12 | 0 |", md)
        self.assertIn("| 4 | 12 | 12 | 12 | 0 | 0 | 0 | 12 | 12 |", md)
        self.assertIn("raised the support price limit in 12", md)

    def test_invalid_rows(self):
        with self.assertRaises(ValueError):
            schedule_report(fixture()[:-1])
        for field, value in [
            ("seed", 1),
            ("b_hits", [1001] * 17),
            ("a_ns", [0] * 17),
            ("update_ns", [1] * 15),
            ("task", "other"),
        ]:
            rows = fixture()
            rows[0][field] = value
            with self.assertRaises(ValueError):
                schedule_report(rows)
