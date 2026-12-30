"""Test every augmented histogram on a small grid and both coin constructions."""

import unittest
from fractions import Fraction as Q
from itertools import product

from schedule import METHODS, omissions, score


class TestSchedule(unittest.TestCase):
    def test_feasibility(self):
        for method in METHODS:
            for alpha in (Q(1, 100), Q(1, 3), Q(3, 4)):
                for h in product(range(5), repeat=3):
                    risk = 0
                    for i, z in enumerate(h):
                        if z:
                            c = list(h)
                            c[i] -= 1
                            risk += z * omissions(c, method, alpha)[i]
                    self.assertLessEqual(risk, alpha * sum(h))
                    if method in ("ordered-all", "blind"):
                        self.assertEqual(risk, alpha * sum(h))

    def test_direct_schedule_enumeration(self):
        probs = [Q(1, 2), Q(1, 4), Q(3, 4)]
        labels = [0, 1, 1, 2, 3, 3]
        v = score(labels, probs)
        reference = sum(min(y + 1, 3) for y in labels)
        for shared in (True, False):
            cost = hits = 0
            count = 4 if shared else 64
            for uniforms in product(range(4), repeat=1 if shared else 3):
                u = uniforms * 3 if shared else uniforms
                keep = [Q(z, 4) >= p for z, p in zip(u, probs, strict=True)]
                for y in labels:
                    for j, k in enumerate(keep):
                        if k:
                            cost += 1
                            if j == y:
                                hits += 1
                                break
            self.assertEqual(v[2 if shared else 3], 100 * (1 - Q(cost * 4, hits * reference)))
            self.assertEqual(100 * (1 - Q(hits, count * 4)), v[1])

    def test_zero_hit_cell(self):
        for rule in METHODS:
            self.assertTrue(all(p <= Q(1, 100) for p in omissions((0, 0, 0), rule)))
        with self.assertRaises(ValueError):
            score([3, 3], [Q(0)] * 3)
