"""Checks of group8.py against exact policies and physical deletion ratios."""
from fractions import Fraction as Q
from importlib.util import find_spec
from itertools import combinations, permutations, product
from math import factorial
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from group8 import ROOT, replay, solve
from test_levels8 import quotas
from test_shared8 import shadow_ratio


def example_policy(deficient):
    """Direct rational replay of the GROUPS.md strategy on one placement."""
    last = Q(2, 15) if 5 in deficient else Q(1, 5)
    saving = Q(0)
    for triples in permutations(range(4)):
        for tail, weight in (((4,)+triples, 1-last), (triples+(4,), last)):
            sound, reward = 0, Q(0)
            for i in (5,)+tail:
                if sound == 4:
                    reward += 3
                elif i not in deficient:
                    reward += (1, 1, 1, 1, Q(3, 4), 0)[i]
                    sound += 1
            saving += weight*reward/factorial(4)
    return saving


class ExactChecks(unittest.TestCase):
    def test_policy_and_physical_shadows(self):
        groups = [(1,)*3]*4 + [(Q(3, 2),)*2, (3,)]
        costs = {(i, j): Q(c) for i, group in enumerate(groups) for j, c in enumerate(group)}
        all_bases, restricted = set(), set()
        for size in range(3):
            for deficient in combinations(range(6), size):
                saving = example_policy(deficient)
                self.assertGreaterEqual(saving, Q(87, 20))
                if size != 2:
                    continue
                self.assertEqual(saving, Q(22, 5) if 5 in deficient else Q(87, 20))
                # Each sound group contains exactly one hit on a basis.
                choices = [[(i, j) for j in range(len(group))]
                           for i, group in enumerate(groups) if i not in deficient]
                for hits in product(*choices):
                    misses = frozenset(costs)-frozenset(hits)
                    all_bases.add(misses)
                    if 5 not in deficient:
                        restricted.add(misses)
        self.assertEqual(shadow_ratio(all_bases, costs), Q(131, 30))
        self.assertEqual(shadow_ratio(restricted, costs), Q(87, 20))

    def test_invalid_distributions(self):
        for law in ({0: .3, 1: .6}, {0: -.1, 1: 1.1}, {0: 1, 2: 0},
                    {0: float("nan"), 1: 1}):
            with self.assertRaises(ValueError):
                replay([2, 2], [0, 0], 1, {ROOT: law})

        # Each split passes the local tolerance but total terminal mass fails.
        policy = {ROOT: {0: 1+8e-9, 1: 0, 2: 0},
                  (frozenset({0}), frozenset()): {1: 1+8e-9, 2: 0}}
        with self.assertRaisesRegex(RuntimeError, "terminal mass"):
            replay([1]*3, [0]*3, 1, policy)


@unittest.skipUnless(find_spec("scipy"), "solver requires SciPy from requirements.txt")
class SolverChecks(unittest.TestCase):
    def test_two_levels_and_one_exception(self):
        for high, low, exact in ((5, 2, Q(49, 20)), (5, 1, Q(37, 15)), (6, 1, Q(14, 5))):
            result = solve([2]*(high+low), [.5]*high+[0]*low, 2)
            self.assertAlmostEqual(result.saving, float(exact), places=8)

    def test_unequal_prices_all_shared_counts(self):
        # Compare to the independent rational suffix formula, including q = m-1.
        prices = (Q(2), Q(9, 4), Q(1), Q(3, 2))
        high, low = Q(1, 2), Q(1, 3)
        private = (high, high, low, low)
        for q in (1, 2, 3):
            bound, _ = quotas([1/b for b in prices], 2, q, high, low)
            exact = sum(private)-q*low+min(bound.values())
            self.assertAlmostEqual(solve(prices, private, q).saving, float(exact), places=8)

    def test_three_levels(self):
        result = solve([3]*6, [1]*4+[.75, 0], 2)
        self.assertEqual(len(result.by_placement), 22)
        for deficient, value in result.by_placement.items():
            self.assertGreaterEqual(value, 4.35-1e-8)
            if len(deficient) == 2 and 5 not in deficient:
                self.assertAlmostEqual(value, 4.35, places=8)
        self.assertAlmostEqual(result.saving, 4.35, places=8)
        for law in result.policy.values():
            self.assertAlmostEqual(sum(law.values()), 1)
            self.assertGreaterEqual(min(law.values()), 0)
        self.assertAlmostEqual(sum(result.prior.values()), 1)
        self.assertGreaterEqual(min(result.prior.values()), 0)
        self.assertAlmostEqual(result.upper, 4.35, places=8)

    def test_solver_status_and_flow(self):
        for result in (SimpleNamespace(success=False, status=2, message="infeasible"),
                       SimpleNamespace(success=True, status=0, x=[0.]*5)):
            with patch("scipy.optimize.linprog", return_value=result):
                with self.assertRaises(RuntimeError):
                    solve([1, 1], [0, 0], 1)

    def test_adversary_audit(self):
        import numpy as np

        # A fair first query is optimal. A prior concentrated on no deficiencies
        # is normalized but permits a response worth one instead of one half.
        for prior, message in (([0, 0, 0], "distribution"), ([1, 0, 0], "best response")):
            result = SimpleNamespace(success=True, status=0, x=np.full(5, .5),
                                     ineqlin=SimpleNamespace(marginals=-np.array(prior)))
            with patch("scipy.optimize.linprog", return_value=result):
                with self.assertRaisesRegex(RuntimeError, message):
                    solve([1, 1], [0, 0], 1)

    def test_inputs(self):
        for prices, private, q in (([1, 2], [0], 1), ([1, 2], [0, 3], 1),
                                   ([1, 0], [0, 0], 1), ([1, float("inf")], [0, 0], 1),
                                   ([1, 1], [0, 0], 2), ([1, 1], [0, 0], 0)):
            with self.assertRaises(ValueError):
                solve(prices, private, q)


if __name__ == "__main__":
    unittest.main()
