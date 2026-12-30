"""Independently price every completion and test every feasible partial observation."""

from fractions import Fraction
from itertools import product
from unittest import TestCase

from boundary import pin
from certify import Problem
from test_certify import schedules, subsets


def independent_threshold(p, actual):
    def cost(a):
        work = checks = solves = 0
        for row, h in enumerate(p.hits):
            stops = [t for t in a if h is not None and t >= h and (row, t) not in actual]
            stop = min(stops, default=p.grid[-1])
            work += stop
            checks += sum(t <= stop for t in a)
            solves += bool(stops)
        if not solves:
            return None
        return Fraction(work, solves), Fraction(checks, solves)

    u, v = cost(p.support)
    prices = []
    for a in schedules(p):
        other = cost(a)
        if other and other[1] < v:
            prices.append((other[0] - u) / (v - other[1]))
    return min(prices, default=None)


class TestBoundary(TestCase):
    def test_all_signs(self):
        for grid in ((0, 1, 2, 3), (0, 1, 4, 10)):
            for hits in product((*grid, None), repeat=2):
                if hits == (None, None):
                    continue
                p = Problem(grid, hits, 1, 1)
                universe = frozenset(
                    (i, t) for i, h in enumerate(hits) if h is not None for t in grid if t > h
                )
                values = {a: independent_threshold(p, a) for a in subsets(universe)}
                for a, expected in values.items():
                    result = pin(p, a)
                    self.assertEqual(expected, result.price)
                    self.assertTrue(result.misses <= a and result.hits <= universe - a)
                    observed = result.misses | result.hits

                    def sufficient(disclosures, expected=expected, values=values, a=a):
                        return all(
                            price == expected
                            for b, price in values.items()
                            if not (a ^ b) & disclosures
                        )

                    self.assertTrue(sufficient(observed))
                    best = next(s for s in subsets(universe) if sufficient(s))
                    self.assertEqual(len(observed), len(best))

    def test_no_positive_needed(self):
        p = Problem((0, 1, 2), (1, 2, 2, 2), 1, 1)
        result = pin(p, {(0, 2)})
        self.assertEqual((result.price, result.hits, result.misses), (11, set(), {(0, 2)}))

    def test_both_signs(self):
        p = Problem((0, 1, 2), (1, 1, 2, 2, 2), 1, 1)
        result = pin(p, {(0, 2)})
        self.assertEqual(result.misses, {(0, 2)})
        self.assertEqual(result.hits, {(1, 2)})

    def test_unbounded(self):
        p = Problem((0, 1, 2), (1, 2), 1, 1)
        result = pin(p, {(0, 2)})
        self.assertEqual((result.price, result.hits, result.misses), (None, set(), {(0, 2)}))
