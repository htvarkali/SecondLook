"""Validation scheduling, including optional parity against the first published pilots."""
import json
import os
import unittest
from unittest.mock import patch

import torch

from . import training


def toy(target=521):
    generator = torch.Generator().manual_seed(123)
    x = torch.randn(100, 8, generator=generator)
    y = torch.randint(26, (100,), generator=generator)
    u = torch.randn(520, 8, generator=generator)
    v = torch.randint(26, (520,), generator=generator)
    # Any attempt to score the holdout fails on this fixture.
    return ((x, y), (u, v), None), target


class ScheduleTests(unittest.TestCase):
    def test_endpoint_only_and_paid_prefix(self):
        calls = []

        def adaptive(step, stats, previous):
            self.assertEqual(len(stats), step)
            self.assertTrue(all(loss >= 0 and 0 <= n <= 64 for loss,n in stats))
            self.assertEqual([t for t,_ in previous], [0] if step <= 15 else [0, 15])
            calls.append(step)
            stats.clear()
            previous.clear()
            return step == 15

        with patch.object(training, "load", return_value=toy()):
            dynamic = training.run("letter", 44, adaptive)
            static = training.run("letter", 44, frozenset({15}))
            sparse = training.run("letter", 44, frozenset())
        self.assertEqual(calls, list(range(5, 81, 5)))
        self.assertEqual([t for t,_ in sparse["checks"]], [0, 80])
        self.assertEqual(dynamic["checks"], static["checks"])
        self.assertEqual(len(dynamic["stats"]), 80)
        self.assertEqual(static["stats"], [])
        self.assertIsNone(dynamic["hit"])
        self.assertIsNone(dynamic["holdout"])
        self.assertLess(0, dynamic["validation_ns"])
        self.assertLess(dynamic["validation_ns"], dynamic["elapsed_ns"])

    def test_initial_hit_stops_without_policy_or_holdout(self):
        with patch.object(training, "load", return_value=toy(target=1)):
            observed = training.run("letter", 44, lambda *_: self.fail("unexpected callback"))
        self.assertEqual(observed["hit"], 0)
        self.assertEqual(observed["steps"], 0)
        self.assertEqual(observed["stats"], [])
        self.assertIsNone(observed["holdout"])

    def test_bad_schedule_and_nonboolean_callback(self):
        for invalid in (frozenset({9}), frozenset({85}), [5], False):
            with self.assertRaises(ValueError):
                training.run("letter", 1, invalid)
        with patch.object(training, "load", return_value=toy()):
            with self.assertRaises(TypeError):
                training.run("letter", 44, lambda *_: 1)

    @unittest.skipUnless(os.getenv("IMPACT_DATA"), "set IMPACT_DATA to replay first pilots")
    def test_first_pilots(self):
        released = json.loads(training.PILOT.read_text())
        for task in training.TASKS:
            row = released[task]["pilots"][0]
            target = released[task]["target"]
            expected = []
            hit = None
            for i,n in enumerate(row["counts"]):
                expected.append((i*5, n))
                if n >= target:
                    hit = i*5
                    break
            for policy in (None, lambda *_: True):
                r = training.run(task, row["seed"], policy)
                self.assertEqual(r["checks"], expected)
                self.assertEqual(r["hit"], hit)
                self.assertEqual(r["steps"], expected[-1][0])
                self.assertEqual(len(r["stats"]), r["steps"] if policy else 0)
                self.assertIsNone(r["holdout"])
