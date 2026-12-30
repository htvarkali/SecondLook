"""Synthetic-only checks for timing estimands and independent pass gates."""

import json
import unittest

import numpy as np
from stats_sync import ARMS, MS, TASKS, _bootstrap, analyze


def records(pair=95, fast=100, twin=100, legacy=110, successes=36):
    prices = dict(pair=pair, fast=fast, twin=twin, legacy=legacy, one=105, stride=80)
    rows = []
    for d, task in enumerate(TASKS):
        for i in range(36):
            for arm in ARMS:
                hit = i < successes
                step = 140 if hit else 240
                rows.append(
                    dict(
                        task=task,
                        seed=391000 + 1000 * d + i,
                        arm=arm,
                        solved=hit,
                        stop=step,
                        wall_ns=prices[arm] * MS,
                        audit_ns=19 * MS,
                        images=6000,
                        secondary=200 if hit else 50,
                        checks=[dict(step=step, images=6000)],
                    )
                )
    return rows


def result(rows):
    return analyze(rows, dict.fromkeys(TASKS, 3600 * MS))[0]


class StatsTest(unittest.TestCase):
    def test_five_percent_boundary_calibration_and_charged_failures(self):
        data = result(records(successes=18))
        json.dumps(data, allow_nan=False)
        self.assertTrue(data["passed"] and data["passed_legacy"])
        cell = data["cells"][0]
        arm = cell["arms"]["pair"]
        self.assertEqual(arm["solves"], 18)
        self.assertEqual(arm["updates"], 18 * (140 + 240))
        self.assertEqual(arm["ms_per_solve"], 190)
        self.assertEqual(arm["with_calibration_ms_per_solve"], 390)
        self.assertEqual(arm["secondary_all"], 0.0625)
        self.assertEqual(arm["secondary_solved"], 0.1)
        c = cell["comparisons"]["pair vs average"]
        self.assertEqual(c["wins"], 36)
        self.assertEqual(c["median_delta_ms"], -5)
        self.assertEqual(c["savings_pct"], 5)
        self.assertEqual(c["with_calibration_savings_pct"], 2.5)
        self.assertFalse(result(records(successes=17))["passed"])

    def test_separate_gates_and_positive_signal(self):
        data = result(records(pair=97))
        self.assertFalse(data["passed"])
        self.assertTrue(data["passed_legacy"])
        c = data["cells"][1]["comparisons"]["pair vs average"]
        self.assertTrue(c["exploratory_positive"])
        self.assertFalse(c["at_least_five_pct"])
        self.assertTrue(result(records(pair=85, fast=110))["passed"])
        self.assertFalse(result(records(pair=85, fast=111))["passed"])
        self.assertFalse(result(records(pair=85, fast=89))["passed"])

    def test_fidelity_and_exploratory_delays(self):
        rows = records(pair=70)
        first = {r["arm"]: r for r in rows[:6]}
        first["one"].update(solved=False, stop=240, checks=[dict(step=240, images=6000)])
        first["stride"].update(stop=160, checks=[dict(step=160, images=6000)])
        data = result(rows)
        self.assertTrue(data["passed"])
        outcomes = data["cells"][0]["vs_fast"]
        self.assertEqual(outcomes["one"]["lost"], 1)
        self.assertEqual(outcomes["stride"]["delayed"], 1)
        for arm in ["legacy", "pair", "fast", "twin"]:
            first[arm]["secondary"] += 1
            data = result(rows)
            self.assertFalse(data["passed"] or data["passed_legacy"])
            first[arm]["secondary"] -= 1
        first["pair"].update(solved=False, stop=240, checks=[dict(step=240, images=6000)])
        self.assertFalse(result(rows)["passed"])

    def test_paired_draws_and_odd_clocks(self):
        rows = records()
        for row in rows:
            row["wall_ns"] += int(row["arm"] == "fast") + row["seed"] % 1000 * MS
        data = result(list(reversed(rows)))
        for i, cell in enumerate(data["cells"]):
            draws = np.random.default_rng(99071 + i).integers(36, size=(20000, 36))
            delta = (draws * MS).sum(axis=1)
            reference = 36 * (100 * MS + 0.5) + delta
            candidate = 36 * 95 * MS + delta
            ordered = np.sort(100 * (1 - candidate / reference))
            c = cell["comparisons"]["pair vs average"]
            self.assertAlmostEqual(c["bootstrap"]["lower_pct"], ordered[249])
            self.assertAlmostEqual(c["bootstrap"]["upper_pct"], ordered[19749])
            self.assertAlmostEqual(c["median_delta_ms"], -5.0000005)

    def test_undefined_and_ranks(self):
        data, md = analyze(records(successes=0), dict.fromkeys(TASKS, 0))
        self.assertFalse(data["passed"])
        json.dumps(data, allow_nan=False)
        self.assertIn("−∞", md)
        c = data["cells"][0]["comparisons"]["pair vs average"]
        self.assertIsNone(c["savings_pct"])
        self.assertEqual(c["bootstrap"]["both_zero"], 20000)
        x = np.ones(20000, dtype=np.int64)
        for n in (249, 250):
            hit = x.copy()
            hit[:n] = 0
            b = _bootstrap((x, hit), (2 * x, x))
            self.assertEqual(b["candidate_zero_only"], n)
            self.assertEqual(b["lower_pct"], 50 if n == 249 else None)

    def test_bad_roster_and_stops(self):
        rows = records()
        for bad in (
            rows[1:],
            rows + [rows[-1]],
            [dict(rows[0], solved=False)] + rows[1:],
            [dict(rows[0], wall_ns=True)] + rows[1:],
        ):
            with self.assertRaises(ValueError):
                result(bad)
