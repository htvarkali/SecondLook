import unittest

import numpy as np
from policies import candidates, forest, predict, replay, tune
from trajectories import NEVER


class PolicyTests(unittest.TestCase):
    def test_precedence_and_cost(self):
        hits = np.array([0, 20, 100, 101, 1000, NEVER])
        scores = np.array([1, 1, 1, .9, .49, .5])
        result = replay('Curvature', hits, scores, 9, .5, 1000)
        np.testing.assert_array_equal(result['cost'], [0, 20, 100, 118, 1018, 118])
        np.testing.assert_array_equal(result['success'], [1, 1, 1, 0, 1, 0])
        np.testing.assert_array_equal(result['measured'], [0, 0, 0, 1, 1, 1])
        late = replay('Late', hits, scores, 9, 0, 1000)
        self.assertFalse(late['measured'].any())
        self.assertEqual(late['cost'].sum(), 2221)
        tangent = replay('Tangent', hits, scores, 9, 2., 1000)
        np.testing.assert_array_equal(tangent['surcharge'], [0, 360, 1800, 1800, 1800, 1800])

    def test_grids_ties_and_no_success(self):
        self.assertEqual(candidates(20000).tolist(), [*range(1000, 8001, 100), 10000, 15000, 20000])
        self.assertEqual(len(candidates(40000)), 75)
        self.assertEqual(tune('Matched', np.array([50, NEVER]), np.array([0., .3]), 9, 20000),
                         {'threshold': .3, 'cutoff': 1000})
        self.assertEqual(tune('Curvature', np.array([NEVER]), np.array([.3]), 9, 40000),
                         {'threshold': 2., 'cutoff': 40000})

    def test_tuning_agrees_with_scalar_search(self):
        h = np.array([30, 100, 151, 1300, 20000, 1300, 3500, NEVER, NEVER])
        s = np.arange(9)/10
        levels = [*np.quantile(s[h > 100], np.linspace(.20, .98, 40)), 2.]

        def cost(level, cutoff):
            warns = [t > 100 and x >= level for t, x in zip(h, s)]
            total = sum((100 if a else min(t, cutoff)) + 18*int(t > 100)
                        for a, t in zip(warns, h))
            return total / sum(t <= cutoff and not a for a, t in zip(warns, h))

        _, threshold, cutoff = min((cost(l, c), l, c) for l in levels for c in candidates(20000))
        self.assertEqual(tune('Curvature', h, s, 9, 20000),
                         dict(threshold=threshold, cutoff=cutoff))

    def test_only_survivors(self):
        x = np.zeros((3, 2))
        h = np.array([1, 100, NEVER])
        m = forest(x, h, 20000, 100)
        self.assertEqual(m, 1.)
        np.testing.assert_equal(predict(m, x, h, 100), [0., 0., 1.])
