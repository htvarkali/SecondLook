"""Sign convention and accounting checks for the exploratory XOR replay."""
import csv
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "curvature"
sys.path.insert(0, str(ROOT / "src" / "curvature"))
from directions import lowest_two

sys.path.pop(0)


def rows(name):
    with (RESULTS / name).open(newline="") as f:
        return list(csv.DictReader(f))


class DirectionTests(unittest.TestCase):
    def test_independent_column_flips_do_not_swap_plus_and_minus(self):
        x = np.random.default_rng(71).normal(size=(4, 9, 9))
        h = x + x.swapaxes(-1, -2)
        values, axes = lowest_two(h)
        eigvals, vectors = np.linalg.eigh(h)
        flips = np.ones_like(vectors)
        flips[0::2, :, 0] = -1
        flips[1:, :, 1] = -1
        with patch.object(np.linalg, "eigh", return_value=(eigvals, vectors * flips)):
            _, flipped = lowest_two(h)
        np.testing.assert_array_equal(axes, flipped)
        np.testing.assert_allclose(h @ axes, axes * values[:, None, :2], atol=1e-13)
        pivots = np.argmax(np.abs(axes), axis=1, keepdims=True)
        self.assertTrue((np.take_along_axis(axes, pivots, axis=1) > 0).all())

    def test_tie_break_uses_first_coordinate(self):
        u = 1 / np.sqrt(2)
        basis = np.array([[-u, -u, 0], [u, -u, 0], [0, 0, 1]])
        eigvals = np.array([-2.0, -1.0, 0.0])
        with patch.object(np.linalg, "eigh", return_value=(eigvals, basis)):
            _, axes = lowest_two(basis @ np.diag(eigvals) @ basis.T)
        np.testing.assert_allclose(axes[0], [u, u])

    def test_degenerate_directions_are_rejected(self):
        for diag in ([-1, -1, 0], [-2, -1, -1]):
            with self.assertRaisesRegex(ValueError, "spectrally isolated"):
                lowest_two(np.diag(diag))


class ReplayTests(unittest.TestCase):
    def test_canonical_sign_matches_stored_immediate_losses(self):
        sys.path.insert(0, str(ROOT / "src"))
        try:
            from gen import Net
        finally:
            sys.path.pop(0)
        net = Net(2, 2)
        weights = np.stack([np.random.default_rng(i).uniform(-1, 1, 9) for i in range(200)])
        immediate = [r for r in rows("per_start.csv")
                     if r["horizon"] == "0" and r["direction"] in {"lowest", "second"}]
        for t in range(1, 301):
            weights -= net.grad(weights)
            if t not in (100, 300):
                continue
            _, axes = lowest_two(net.hess(weights))
            for j, name in enumerate(("lowest", "second")):
                for radius in (0.001, 0.01, 0.1):
                    panel = [r for r in immediate if int(r["step"]) == t and
                             r["direction"] == name and float(r["radius"]) == radius]
                    self.assertEqual([int(r["seed"]) for r in panel], list(range(200)))
                    for sign, key in ((1, "plus"), (-1, "minus")):
                        observed = np.array([float(r[key]) for r in panel])
                        expected = net.loss(weights + sign * radius * axes[:, :, j])
                        np.testing.assert_allclose(observed, expected, atol=1e-12, rtol=0)

    def test_endpoint_table_matches_paired_outcomes(self):
        trials = rows("endpoints_by_start.csv")
        summaries = rows("endpoints.csv")
        self.assertEqual(len(trials), 1600)
        self.assertEqual(len(summaries), 8)
        for arm in summaries:
            cases = [r for r in trials if r["direction"] == arm["direction"]
                     and r["radius"] == arm["radius"]]
            self.assertEqual({int(c["seed"]) for c in cases}, set(range(200)))
            lost = sum(float(c["reference"]) < .01 <= float(c["treated"]) for c in cases)
            won = sum(float(c["reference"]) >= .01 > float(c["treated"]) for c in cases)
            self.assertEqual((won, lost), (int(arm["rescued"]), int(arm["spoiled"])))
            self.assertEqual(int(arm["misses"]), int(arm["original_misses"]) + lost - won)


if __name__ == "__main__":
    unittest.main()
