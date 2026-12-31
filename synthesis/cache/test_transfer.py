"""Independent finite-population and accounting checks using synthetic inputs."""
from fractions import Fraction as F
from math import comb
import unittest

import numpy as np

import quality
from transfer import ceiling, pooled_bounds, rejection_curves, tail_table


class TransferTests(unittest.TestCase):
    def test_tail_table(self):
        for size in range(1, 10):
            for draw in range(size+1):
                tails = tail_table(size, draw, size)
                for errors in range(size+1):
                    total = 0
                    for x in range(draw+1, -1, -1):
                        if x <= draw:
                            total += comb(errors, x)*comb(size-errors, draw-x)
                        self.assertAlmostEqual(tails[errors, x], total/comb(size, draw))
        with self.assertRaises(ValueError):
            tail_table(3, 4, 2)

    def test_curves_and_bounds(self):
        # The example in QUALITY.md, compared with direct rational tail sums.
        weights = {12: 2, 14: 2}
        for risk in (0, 10):
            curves = rejection_curves(60, 30, 12, 10, weights, risk)
            exact = {}
            for k, curve in curves.items():
                exact[k] = {c: quality.power(30, 10-c, k-c, 12, F(risk, 1000),
                                             randomized=False) for c in range(k+1)}
                np.testing.assert_allclose(curve, list(map(float, exact[k].values())),
                                           rtol=0, atol=1e-14)
            for mass in (0, 27, 39, F(91, 2), 52):
                target = quality.robust_credit(exact, weights, mass)
                self.assertAlmostEqual(pooled_bounds(curves, weights, float(mass)), float(target))
            # Restrict to the ten-item group of the synthetic example.
            capped = {k: v[:11] for k, v in curves.items()}
            self.assertAlmostEqual(19*pooled_bounds(capped, weights, 39), 32072/609)
        with self.assertRaises(ValueError):
            rejection_curves(60, 10, 12, 10, weights, 10)

    def test_nonmonotone_curve(self):
        curves = {1: np.array([1., 0., .5]), 2: np.array([0., .75, .25])}
        weights = {1: 1, 2: 2}
        self.assertEqual(pooled_bounds(curves, weights, 0), 0)
        self.assertEqual(pooled_bounds(curves, weights, 3), .25)
        with self.assertRaises(ValueError):
            pooled_bounds(curves, weights, 7)
        with self.assertRaises(ValueError):
            pooled_bounds(curves, {1: 1}, 3)

    def test_ceiling(self):
        # Two campaigns of four starts each. The 80 ms repriced single bill
        # includes the 8 ms switch and has already omitted two 2 ms suffixes.
        def stats(ms):
            return dict(elapsed_ns=(ms+5)*10**6, validation_ns=15*10**6,
                        tariff_ns=10*10**6)

        arms = dict(full=stats(88), uniform=stats(72), single=stats(80))
        arms["single"].update(extraction_ns=10**6, sorting_ns=2*10**6, repack_ns=5*10**6)
        bound = ceiling(arms, rejected=2, maximum=5, suffix=2, campaigns=2, starts=4)
        self.assertEqual(bound["restored_ms"], 84/8)
        self.assertEqual(bound["all_rejected_ms"], 74/8)
        self.assertEqual(bound["target_ms"], .97*9)
        self.assertAlmostEqual(bound["required_rejections"], (84-.97*72)/2)
        self.assertEqual(bound["switch_ms_per_campaign"], 4)
        self.assertAlmostEqual(bound["remaining_ms_per_campaign"], (74-.97*72)/2)
        with self.assertRaises(ValueError):
            ceiling(arms, rejected=6, maximum=5, suffix=2, campaigns=2, starts=4)


if __name__ == "__main__":
    unittest.main()
