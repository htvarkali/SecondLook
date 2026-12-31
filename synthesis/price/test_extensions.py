"""Independent finite checks for the launch and clustered-count arguments."""
from fractions import Fraction as F
from itertools import product
from math import sqrt, pi
import unittest

import numpy as np


class LaunchTests(unittest.TestCase):
    def test_path_telescope(self):
        # Include nonmonotone prices to avoid depending on linearity.
        t = (0, 11, 9, 15, 17, 23)
        N = 5
        for bits in product((0, 1), repeat=N-1):
            prefix = [0] + [i for i, flag in enumerate(bits, 1) if flag]
            pairs = list(zip(prefix, prefix[1:]))
            overhead = sum(t[n-m] + t[N-n] - t[N-m] for m, n in pairs)
            for reject in (False, True):
                if reject and not pairs:
                    continue
                actual = sum(t[n-m] for m, n in pairs)
                if not reject:
                    actual += t[N-prefix[-1]]
                expected = t[N] + overhead - reject*t[N-prefix[-1]]
                self.assertEqual(actual, expected)

    def test_affine_profile_exact_example(self):
        # a=1/16, d=2, b=1. First correct mass a, second 3a,
        # geometric endpoint z=1/4. Single thresholds are both 1.
        a, z = F(1, 16), F(1, 4)
        w = (1/a-1, 1/z-1)
        self.assertEqual([x*y/(1-y) for x, y in zip(w, (a, z))], [1, 1])
        gross = a*w[0] + (z-a)*w[1]
        extra = (1+z-a)-z
        self.assertEqual(gross/extra, F(8, 5))
        self.assertEqual(gross/extra, (2-a/z-z)/(1-a))

    def test_launch_envelope_against_dense_scan(self):
        for a, b in [(.01, 1), (.05, .17), (.7, .9), (.1, .1)]:
            for d in (2, 3, 4, 11):
                x = np.linspace(a, b, 50001)
                z = min(b, a**(1/d))

                def height(t):
                    return (1+(d-1)*(1-(a/t)**(1/(d-1)))-t)/(1-a)

                self.assertAlmostEqual(max(height(x)), height(z), places=6)


class ClusterTests(unittest.TestCase):
    def test_length_weighting_with_correlated_counts(self):
        # With equal probability a start is empty, short and failing,
        # or long and successful. Long starts repeat the exact same count.
        starts = [(), (0,), (2, 2, 2)]
        actions = [(0., 0., 0.), (.6, .25, -.4), (.4, .2, -.15)]
        m, H = 5, 3
        p = sum(map(len, starts))/(len(starts)*H)
        value = [sum(v[k] for s in starts for k in s)/(len(starts)*H*p) for v in actions]
        self.assertAlmostEqual(value[1], -.15)
        total = 0
        for sample in product(starts, repeat=m):
            scores = [sum(v[k] for s in sample for k in s) for v in actions]
            # Conditioning on a uniformly selected slot recovers all-count scores.
            for v, observed in zip(actions, scores):
                slot_sum = sum(v[s[j]] if j < len(s) else 0 for s in sample for j in range(H))
                self.assertAlmostEqual(observed/(m*H), slot_sum/(m*H))
            chosen = max(range(len(scores)), key=scores.__getitem__)
            total += max(value)-value[chosen]
        width = max(value)-min(value)
        upper = (sqrt(pi/8)+width*sqrt(1-p)/2)/sqrt(m*p)
        self.assertGreater(total, 0.)
        self.assertLessEqual(total/(len(starts)**m), upper)


if __name__ == "__main__":
    unittest.main()
