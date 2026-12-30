"""Independent exact primal and dual checks for ONE_REPEAT.md. Standard library only."""

import unittest
from fractions import Fraction as F
from itertools import combinations
from math import comb


def partitions(t, slots=()):
    """All schedules up to relabeling, excluding the impossible all-distinct case."""
    if len(slots) == t:
        if len(set(slots)) < t:
            yield slots
        return
    for label in range(max(slots, default=-1) + 2):
        yield from partitions(t, slots + (label,))


def pair_schedule(t, i, j):
    return tuple(i if k == j else k for k in range(1, t + 1))


def game(case, t, weights, p=F(1, 2)):
    """Compute losses from actual prefix slot counts, without rank-cost formulas."""
    q = len(weights)
    subsets = list(combinations(range(1, t + 1), q))
    base = sum(w * p**j for j, w in enumerate(weights, 1))
    unit = (1 - p) * p ** (q - 1) * weights[-1]

    def loss(slots, subset):
        seen = set()
        total = 0
        for time, weight in zip(subset, weights):
            seen.add(slots[time - 1])
            total += weight * p ** len(seen)
        return total

    def worst(primal):
        case.assertEqual(sum(primal.values()), 1)
        case.assertGreaterEqual(min(primal.values()), 0)
        case.assertTrue(all(1 <= i < j <= t for i, j in primal))
        schedules = [(pair_schedule(t, *pair), mass) for pair, mass in primal.items()]
        return max(sum(a * loss(row, qs) for row, a in schedules) for qs in subsets)

    def certify(primal, dual, excess):
        target = base + unit * excess
        case.assertEqual(worst(primal), target)
        case.assertEqual(sum(dual.values()), 1)
        case.assertGreaterEqual(min(dual.values()), 0)
        case.assertLessEqual(dual.keys(), set(subsets))
        # At T=11 check all pairs using the refinement lemma. At T<=7 check
        # every partition, including schedules that leave slots unused.
        rows = (
            partitions(t)
            if t <= 7
            else (pair_schedule(t, *pair) for pair in combinations(range(1, t + 1), 2))
        )
        best = min(sum(a * loss(row, qs) for qs, a in dual.items()) for row in rows)
        case.assertEqual(best, target)

    return worst, certify


def terminal(t):
    return {(i, t): F(1, t - 1) for i in range(1, t)}


def mixture(t, lam):
    return {
        (i, j): a / (t - 2)
        for i in range(1, t - 1)
        for j, a in ((t - 1, lam), (t, 1 - lam))
    }


def dual_law(t, q, r):
    """Always include T. Include T-1 with probability r, then fill uniformly."""
    return {
        prefix + suffix: mass / comb(t - 2, q - len(suffix))
        for suffix, mass in (((t,), 1 - r), ((t - 1, t), r))
        if mass
        for prefix in combinations(range(1, t - 1), q - len(suffix))
    }


class OneRepeatTests(unittest.TestCase):
    def test_terminal_boundary_and_zero_final_weight(self):
        for weights in ((2, 0, F(3, 4), 1), (1, 2, 3, 0)):
            _, certify = game(self, 7, weights)
            certify(terminal(7), dual_law(7, 4, F(1, 2)), F(1, 2))

    def test_unit_weight_example(self):
        worst, certify = game(self, 11, (1,) * 4, F(1, 3))
        mixed = mixture(11, F(1, 9))
        certify(mixed, dual_law(11, 4, F(1, 3)), F(8, 27))
        self.assertEqual(
            worst(terminal(11)) - worst(mixed), F(2, 81) * (F(3, 10) - F(8, 27))
        )

    def test_second_boundary_and_interior(self):
        # Exact boundary, a longer qualifying sequence, and r=1.
        for t, weights, lam, excess in (
            (7, (1, F(3, 4), F(1, 4), 1), F(1, 4), F(9, 20)),
            (7, (7, 3, F(3, 16), F(1, 4), 1), F(2, 11), F(36, 55)),
            (5, (0, 1, 0, 1), F(1, 3), F(2, 3)),
        ):
            q = len(weights)
            worst, certify = game(self, t, weights)
            mixed = mixture(t, lam)
            certify(mixed, dual_law(t, q, (q - 1) * lam), excess)
            self.assertLess(worst(mixed), worst(terminal(t)))

    def test_just_below_second_boundary(self):
        worst, _ = game(self, 7, (1, F(749, 1000), F(1, 4), 1))
        mixed = mixture(7, F(1, 4))
        improved = mixed.copy()
        delta, epsilon = F(1, 100), F(1, 10**6)
        for i in range(1, 5):
            improved[i, 5] = delta / 4
            improved[i, 7] -= epsilon / 4
        improved[5, 7] -= 3 * delta / 4
        improved[5, 6] += epsilon - delta / 4
        self.assertLess(worst(improved), worst(mixed))

    def test_final_only_uniform_pair_is_strictly_better(self):
        worst, certify = game(self, 7, (0, 0, 0, 1))
        primal = {pair: F(1, 21) for pair in combinations(range(1, 8), 2)}
        dual = {qs: F(1, 35) for qs in combinations(range(1, 8), 4)}
        certify(primal, dual, F(2, 7))
        self.assertLess(worst(primal), worst(mixture(7, F(1, 3))))


if __name__ == "__main__":
    unittest.main()
