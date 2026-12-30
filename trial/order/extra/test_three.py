"""Exact primal/dual checks over small assignments, including monochrome triples."""

import unittest
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from math import comb, lcm

from three import critical_mix, dual, edge_prices, value


def partitions(t, b, prefix=()):
    if len(prefix) == t:
        yield prefix
    else:
        for x in range(min(b, max(prefix, default=-1) + 2)):
            yield from partitions(t, b, prefix + (x,))


def _tests(t, b, p):
    weights = dual(t, b, p)
    assert sum(weights.values()) == 1 and min(weights.values()) >= 0
    mix = critical_mix(t, b, p)
    triples = list(combinations(range(t), 3))
    base = p + p**2 + p**3
    price = (value(t, b, p) - base) / (p**2 * (1 - p))
    lam = 1 + 1 / p
    if lam <= t - 3:
        costs = edge_prices(weights, lam)
        assert len(costs) == comb(t, 2) and set(costs.values()) == {(lam + 2) / comb(t, 2)}
    d = lcm(*(w.denominator for w in weights.values()))
    scaled = [int(d * weights.get(q, 0)) for q in triples]
    total = Counter()
    pay = defaultdict(Counter)
    best = None
    a, c = lam.numerator, lam.denominator
    for assignment in partitions(t, b):
        dual_cost = 0
        valid = len(set(assignment)) == b and max(Counter(assignment).values()) <= 2
        tag = 0
        if mix is not None:
            tag = sum(x in assignment[-2:] for x in assignment[:-2])
            valid = valid and assignment[-2] != assignment[-1] and tag in mix
        if valid:
            total[tag] += 1
        for index, (i, j, k) in enumerate(triples):
            x, y, z = assignment[i], assignment[j], assignment[k]
            # Direct prefix probabilities, expressed as scaled excess over
            # the three-distinct baseline. Four mutually exclusive cases.
            v = (2 * a - c if x == z else a) if x == y else (c if z == x or z == y else 0)
            dual_cost += scaled[index] * v
            if valid:
                pay[tag][index] += v
        best = dual_cost if best is None else min(dual_cost, best)
    law = {0: Fraction(1)} if mix is None else mix
    assert set(total) == set(law)
    worst = max(
        sum(prob * pay[h][j] / (c * total[h]) for h, prob in law.items())
        for j in range(len(triples))
    )
    return Fraction(best, d * c), price, worst


class HighRiskTests(unittest.TestCase):
    def test_certificates(self):
        for t in range(5, 9):
            for b in range((t + 1) // 2, t):
                for p in {Fraction(2, 2 * t - 7), Fraction(3, 4), Fraction(1, 2)}:
                    if p * (t - 3) <= 1:
                        continue
                    with self.subTest(t=t, b=b, p=p):
                        lower, formula, upper = _tests(t, b, p)
                        self.assertEqual(lower, formula)
                        self.assertEqual(upper, formula)

    def test_invalid_regime(self):
        for t, b, p in [
            (4, 3, Fraction(3, 4)),
            (7, 3, Fraction(1, 2)),
            (8, 6, Fraction(1, 5)),
            (8, 4, 0.7),
        ]:
            with self.assertRaises(ValueError):
                value(t, b, p)
