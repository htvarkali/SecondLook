"""Synthetic post hoc tests. Never start training."""

import unittest

from latency import sensitivity
from test_read_stats import records, result


class SensitivityTest(unittest.TestCase):
    def evaluate(self, rows):
        return sensitivity(rows, result(rows)["cells"][0])

    def test_point(self):
        d = self.evaluate(records(joint=97))
        self.assertEqual(d["for_point_ns"], 2000000)
        self.assertEqual(d["for_interval_ns"], 0)
        self.assertEqual(d["for_both_ns"], 2000000)

    def test_strict_and_already_met(self):
        self.assertEqual(self.evaluate(records(joint=95))["for_both_ns"], 0)
        self.assertEqual(self.evaluate(records(joint=100))["for_interval_ns"], 1)

    def test_no_credit_if_fidelity_or_read_condition_fails(self):
        self.assertFalse(self.evaluate(records(successes=11))["applicable"])
        rows = records()
        for r in rows:
            if r["arm"] == "joint":
                r["checks"][0]["stages"] = [12]
        self.assertFalse(self.evaluate(rows)["applicable"])

    def test_interval_requires_more(self):
        rows = records(joint=83)
        for row in rows:
            if row["arm"] == "joint" and row["seed"] % 4 == 0:
                row["wall_ns"] = 131000000
        d = self.evaluate(rows)
        self.assertEqual(d["for_point_ns"], 0)
        self.assertGreater(d["for_interval_ns"], 0)
