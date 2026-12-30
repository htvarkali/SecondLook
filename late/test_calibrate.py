"""Synthetic checks only. No training, hardware access or stored decisions required."""

import json
import unittest
from math import comb

from calibrate import fit
from scipy.stats import hypergeom


def path(index, hits):
    row = [0] * 24
    row[index - 1] = hits
    return row


class CalibrationTests(unittest.TestCase):
    def test_lower_median_first_sixteen_and_horizon(self):
        rows = [path(i, k) for i, k in [(1, 300), (16, 200), (3, 400), (1, 500), (1, 0), (1, 0)]]
        rows[4][16] = 1000
        out = fit("noisy100", rows)
        self.assertEqual(out["target"], 200)
        self.assertEqual(out["first_hits"], [10, 160, 30, 10, 170, None])
        self.assertEqual(out["below_checks"], 15 + 2 + 16 + 24)
        self.assertEqual(out["prefix"], 512)
        for t in range(512, 4097, 512):
            self.assertEqual(out["scores"][str(t)], 57 * (6000 - t) * 10**12)
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

    def test_last_check_and_shortest_tie(self):
        for task, floor in (("noisy100", 120), ("tiny200", 60)):
            out = fit(task, [path(24, floor)] * 6)
            self.assertEqual((out["target"], out["start"], out["grid"]), (floor, 240, [240]))
            self.assertEqual(out["below_checks"], 0)
            self.assertEqual(out["prefix"], 512)
            self.assertEqual(set(out["scores"].values()), {0})

    def test_independent_cutoffs_and_per_check_rounding(self):
        rows = [path(6, 120)] + [path(7, 120) for _ in range(5)]
        for row in rows[1:]:
            row[5] = 109
        out = fit("noisy100", rows)
        self.assertEqual(out["grid"], list(range(60, 241, 10)))
        self.assertEqual(out["below_checks"], 5)
        # Integer hypergeometric CDF by sampling subsets, independent of screen.boundaries.
        scores, cuts = {}, {}
        for n in range(512, 4097, 512):
            total = comb(6000, n)
            s = 0
            for k in range(121):
                s += comb(120, k) * comb(5880, n - k)
                if 100 * s > total:
                    break
            cuts[n] = k - 1
            p = float(hypergeom.cdf(k - 1, 6000, 109, n))
            scores[str(n)] = 5 * (6000 - n) * round(p * 10**12)
        winner = int(max(scores, key=scores.get))
        self.assertEqual(out["scores"], scores)
        self.assertEqual((out["prefix"], out["cutoff"]), (winner, cuts[winner]))

    def test_fail_closed(self):
        rows = [path(3, 119)] * 6
        with self.assertRaisesRegex(ValueError, "Calibration failed"):
            fit("noisy100", rows)
        for task, bad in [("other", rows), ("tiny200", rows[:5]), ("tiny200", [[0] * 23] * 6)]:
            with self.assertRaises(ValueError):
                fit(task, bad)
        for bad_count in (True, 1.0, -1, 6001):
            with self.assertRaises(ValueError):
                fit("tiny200", [path(1, bad_count)] * 6)


if __name__ == "__main__":
    unittest.main()
