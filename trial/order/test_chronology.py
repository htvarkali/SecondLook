"""Exact primal and dual certificates by small exhaustive enumeration."""

import unittest
from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb

from chronology import balanced_triple, single_repeat_value, triple_value


def partitions(t, b, assignment=()):
    """Every deterministic assignment up to a permutation of the slots."""
    if len(assignment) == t:
        yield assignment
    else:
        for c in range(min(b, max(assignment, default=-1) + 2)):
            yield from partitions(t, b, assignment + (c,))


def payoff(assignment, qualifying, p, weights):
    seen = set()
    result = 0
    for t, w in zip(qualifying, weights):
        seen.add(assignment[t])
        result += w * p ** len(seen)
    return result


def verify_game(case, t, b, p, weights, value, chosen, dual):
    """An upper bound for every subset and a lower bound for every allocation.

    Each candidate optimal assignment here uses every label, so every
    unlabeled partition represented in its orbit has exactly b! labelings.
    """
    sets = list(combinations(range(t), len(weights)))
    case.assertEqual(sum(dual.values()), 1)
    upper = Counter()
    count = 0
    for a in partitions(t, b):
        lower = sum(prob * payoff(a, subset, p, weights) for subset, prob in dual.items())
        case.assertGreaterEqual(lower, value, (t, b, p, a))
        if chosen(a):
            case.assertEqual(len(set(a)), b)
            count += 1
            for subset in sets:
                upper[subset] += payoff(a, subset, p, weights)
    case.assertGreater(count, 0)
    case.assertEqual(max(upper.values()) / count, value, (t, b, p, weights))


def terminal_dual(t, q):
    mass = Fraction(1, comb(t - 1, q - 1))
    return {prefix + (t - 1,): mass for prefix in combinations(range(t - 1), q - 1)}


def five_dual(t):
    dual = Counter()
    for five in combinations(range(t), 5):
        for pair in combinations(five[:-1], 2):
            dual[pair + (five[-1],)] += Fraction(1, 6 * comb(t, 5))
    return dual


class ChronologyTests(unittest.TestCase):
    def test_two_slots_all_assignments(self):
        for t in range(3, 10):
            for p in (Fraction(1, 100), Fraction(4, 5)):
                value = triple_value(t, 2, p)

                def strategy(a):
                    if t == 3:
                        return a[0] != a[1]
                    return abs(a.count(0) - a.count(1)) <= 1

                dual = five_dual(t) if t >= 5 else terminal_dual(t, 3)
                verify_game(self, t, 2, p, [1] * 3, value, strategy, dual)
                if t >= 4:
                    self.assertEqual(value, balanced_triple(t, 2, p))

    def test_sparse_all_assignments(self):
        for t in range(4, 8):
            for b in range(max(3, (t + 1) // 2), t):
                for p in (Fraction(1, 100), Fraction(1, max(2, t - 3))):

                    def strategy(a):
                        counts = [a[:-1].count(j) for j in range(b)]
                        return min(counts) >= 1 and max(counts) <= 2 and counts[a[-1]] == 1

                    value = triple_value(t, b, p)
                    verify_game(self, t, b, p, [1] * 3, value, strategy, terminal_dual(t, 3))
                    gap = (
                        2 * p * (1 - p) * (2 * b - t) * (1 - p * (t - 3)) / (t * (t - 1) * (t - 2))
                    )
                    self.assertEqual(balanced_triple(t, b, p) - value, gap)

    def test_single_repeat_all_assignments(self):
        for t in range(3, 8):
            for q in range(3, t + 1):
                for p in (Fraction(1, 100), Fraction(3, 4)):
                    weights = [0] * (q - 2) + [(t - q) * p, q - 2]
                    if p == Fraction(1, 100):
                        weights = [1] * q
                    value = single_repeat_value(t, weights, p)
                    verify_game(
                        self,
                        t,
                        t - 1,
                        p,
                        weights,
                        value,
                        lambda a: len(set(a[:-1])) == t - 1,
                        terminal_dual(t, q),
                    )
                    if q == 3 and p == Fraction(1, 100):
                        self.assertEqual(value, triple_value(t, t - 1, p))

    def test_limits_and_rejected_cases(self):
        p = Fraction(1, 10)
        self.assertEqual(triple_value(5, 1, p), 3 * p)
        self.assertEqual(triple_value(5, 8, p), p + p * p + p**3)
        with self.assertRaises(ValueError):
            triple_value(16, 4)
        with self.assertRaises(ValueError):
            triple_value(9, 6, Fraction(1, 2))
        with self.assertRaises(ValueError):
            single_repeat_value(5, [1, 0, 1])
        with self.assertRaises(ValueError):
            triple_value(5, 2, 0.01)


if __name__ == "__main__":
    unittest.main()
