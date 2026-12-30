"""Fast checks for the independent path audit. Run src/check_paths.py for full budgets."""
import unittest

import numpy as np

from check_paths import MISS, SETTINGS, STEP, evaluate, perturb, truth_table
from gen import Net
from trajectories import library


class AuditTests(unittest.TestCase):
    def test_strict_threshold_at_exact_equality(self):
        # All zero weights produce output 1/2 and exactly representable MSE 1/4.
        compiled = library()
        for d, m, _, _ in SETTINGS:
            w = np.zeros((1, m*(d+2)+1))
            hit = np.empty(1, np.int32)
            for cutoff, expected in [(.25, MISS), (np.nextafter(.25, 1.), 0)]:
                self.assertEqual(compiled(w, hit, 1, d, m, 0, 1., cutoff), 0)
                self.assertEqual(hit.item(), expected)

    def test_complex_step_reference_on_synthetic_starts(self):
        rng = np.random.default_rng(113)
        for d, m, radius, _ in SETTINGS:
            net = Net(d, m)
            w = rng.uniform(-radius, radius, (4, net.p))
            x, y = truth_table(d)
            loss, gradient = evaluate(w, x, y, m)
            displaced, shifted = evaluate(perturb(w), x, y, m)
            g = displaced.imag.reshape(w.shape) / STEP
            h = shifted.imag.reshape(len(w), net.p, net.p).swapaxes(1, 2) / STEP
            for a, b in ((loss, net.loss(w)), (g, gradient), (g, net.grad(w)), (h, net.hess(w))):
                np.testing.assert_allclose(a, b, atol=1e-13, rtol=0)


if __name__ == "__main__":
    unittest.main()
