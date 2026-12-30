"""Tests against sklearn and an independent exhaustive acquired-feature oracle."""
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from diagnostics.policies.policy import CUTS
from impact.filter import build, build_point


def fixture(x, y, *, price=100., cutoff=80, trees=1):
    forest = RandomForestRegressor(n_estimators=trees, random_state=45, n_jobs=1,
                                   bootstrap=trees > 1, max_features=1.)
    forest.fit(x, y)
    return SimpleNamespace(base=SimpleNamespace(models={"TimeRich": forest}),
                           price=price, cutoff=cutoff)


class FilterTests(unittest.TestCase):
    def test_constant_and_near_tie(self):
        x = np.zeros((1, 28))
        y = np.ones((1, 28))
        for price, expected in [(69., -1), (70.-1e-10, 0), (70., 0), (70.+1e-10, 0), (71., 1)]:
            self.assertEqual(build(fixture(x, y, price=price))(x[0, :24]), expected)
        self.assertEqual(build(SimpleNamespace(price=None))(x[0, :24]), 0)

    def test_tied_threshold_and_unknown_split(self):
        # The same cheap coordinate appears repeatedly on a root-to-leaf path.
        x = np.zeros((8, 28))
        x[:, 0], x[:, 24] = np.array(list(product(range(4), range(2)))).T
        y = np.ones((8, 28))
        y[:, :14] = np.array([0, 0, 1, 1, 0, 1, 0, 0])[:, None]
        policy = fixture(x, y)
        decide = build(policy)
        predict = build_point(policy.base.models["TimeRich"])
        for a, sign in [(0., -1), (.5, -1), (.5+1e-10, -1), (.500001, 1),
                        (1.5, 1), (2., 0), (3., -1)]:
            self.assertEqual(decide([a]+[0.]*23), sign)
            for b in (-1e8, .5, 1e8):
                row = [a]+[0.]*23+[b, 0., 0., 0.]
                expected = policy.base.models["TimeRich"].predict([row])[0]
                np.testing.assert_array_equal(predict(row), expected)

    def test_point_matches_sklearn(self):
        rng = np.random.default_rng(23)
        for width, dim in [(24, 28), (28, 28), (25, 26)]:
            x = rng.normal(size=(90, width))
            y = rng.uniform(size=(90, dim))
            forest = fixture(x, y, trees=17).base.models["TimeRich"]
            predict = build_point(forest)
            rows = rng.normal(size=(120, width))
            np.testing.assert_array_equal([predict(a) for a in rows], forest.predict(rows))

    def test_all_acquired_completions(self):
        # Binary training means the only possible acquired cut is 0.5. The
        # 16 combinations therefore cover every real completion in every tree.
        rng = np.random.default_rng(22)
        x = np.zeros((144, 28))
        x[:, :3] = rng.normal(size=(144, 3))
        x[:, 24:] = rng.integers(2, size=(144, 4))
        y = np.full((144, 28), .8)
        y[:, 4] = (x[:, 0]+x[:, 24]-x[:, 27] > 0)
        policy = fixture(x, y, cutoff=int(CUTS[4]), price=40., trees=11)
        decide = build(policy)
        forest = policy.base.models["TimeRich"]
        observed = set()
        for prefix in x[:40, :24]:
            rows = np.array([list(prefix)+list(z) for z in product([0., 1.], repeat=4)])
            output = np.array([t.predict(rows) for t in forest.estimators_])
            margins = 40*output[:, :, 4]-25*output[:, :, 18]
            lower = margins.min(axis=1).mean()
            upper = margins.max(axis=1).mean()
            sign = decide(prefix)
            observed.add(sign)
            self.assertEqual(sign, int(lower > 1e-9) - int(upper < -1e-9))
            if sign:
                self.assertTrue(np.all(sign*margins.mean(axis=0) > 0))
        self.assertEqual(observed, {-1, 0, 1})

    def test_bad_input(self):
        decide = build(fixture(np.zeros((1, 28)), np.ones((1, 28))))
        for row in ([0.]*23, [0.]*28, [np.nan]*24, [np.inf]*24):
            with self.assertRaises(ValueError):
                decide(row)


if __name__ == "__main__":
    unittest.main()
