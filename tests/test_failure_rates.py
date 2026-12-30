"""Regression checks for the generator and the archived Task 1 tables."""

import csv
import unittest
from pathlib import Path

import numpy as np

from failure_rates import NETWORKS, classify
from gen import Net, SET, run


RESULTS = Path(__file__).resolve().parents[1] / "results"


def load_rows(filename):
    with (RESULTS / filename).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


class GeneratorTests(unittest.TestCase):
    def test_truth_tables_and_derivatives(self):
        expected = {2: [0, 1, 1, 0], 3: [0, 1, 1, 0, 1, 0, 0, 1]}
        for name, parameters in zip(NETWORKS, [13, 17, 16, 21], strict=True):
            with self.subTest(name=name):
                net = Net(*SET[name])
                self.assertEqual(net.p, parameters)
                np.testing.assert_array_equal(net.Y, expected[net.d])
                for error in net.check():
                    self.assertLess(error, 1e-8)
                weights = np.random.default_rng(7).normal(size=(3, net.p))
                hessian = net.hess(weights)
                np.testing.assert_allclose(hessian, hessian.swapaxes(1, 2), atol=1e-14)

    def test_loss_checkpoints_count_completed_updates(self):
        net = Net(2, 3)
        trial = run(net, 17, 3, T=10, record=False)
        weights = np.random.default_rng(17).uniform(-1, 1, (3, net.p))
        for _ in range(9):
            weights -= net.grad(weights)
        np.testing.assert_allclose(trial["F90"], net.loss(weights))
        weights -= net.grad(weights)
        np.testing.assert_allclose(trial["F"], net.loss(weights))


class FailureRateTests(unittest.TestCase):
    def test_strict_boundaries(self):
        earlier = np.array([0.02, 0.02, 0.02, 0.02])
        final = np.array([0.009, 0.01, 0.99 * 0.02, 0.02])
        failed, improving = classify(earlier, final)
        np.testing.assert_array_equal(failed, [False, True, True, True])
        np.testing.assert_array_equal(improving, [False, True, False, False])

    def test_nonfinite_losses_are_rejected(self):
        for earlier, final in [(np.inf, 0.1), (0.1, np.nan)]:
            with self.assertRaises(ValueError):
                classify(np.array([earlier]), np.array([final]))

    def test_archived_counts_from_raw_losses(self):
        runs = load_rows("task1_runs.csv")
        summaries = load_rows("task1_failure_rates.csv")
        self.assertEqual(len(runs), 800)
        self.assertCountEqual([s["network"] for s in summaries], NETWORKS)
        for summary in summaries:
            name = summary["network"]
            with self.subTest(name=name):
                group = [r for r in runs if r["network"] == name]
                self.assertEqual(int(summary["runs"]), 200)
                self.assertCountEqual([int(r["run_index"]) for r in group], range(200))
                failures = improving = 0
                for row in group:
                    self.assertEqual(row["batch_seed"], summary["batch_seed"])
                    earlier, final = float(row["loss_18000"]), float(row["loss_20000"])
                    self.assertTrue(np.isfinite([earlier, final]).all())
                    failed = final >= 0.01
                    falling = failed and final < 0.99 * earlier
                    self.assertEqual(int(row["failed"]), failed)
                    self.assertEqual(int(row["improving_failure"]), falling)
                    failures += failed
                    improving += falling
                self.assertEqual(int(summary["failures"]), failures)
                self.assertEqual(float(summary["failure_rate"]), failures / 200)
                self.assertEqual(int(summary["improving_failures"]), improving)
