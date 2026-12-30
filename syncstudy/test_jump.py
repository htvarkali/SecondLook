"""Exhaustive tiny ordered-string checks of the adaptive jump optimizer."""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from math import comb
import unittest

from jump import evaluate, fit


def _panel(size, counts):
    for k in counts:
        weight = Fraction(1, comb(size, k))
        for where in combinations(range(size), k):
            yield tuple(int(i in where) for i in range(size)), k, weight


def _score(grid, cuts, size, target, counts, fee, penalty):
    """Solve directly over all revealed strings, allowing arbitrary history."""
    grid = [0, *grid]
    cuts = [-1, *cuts]
    states = [defaultdict(list) for _ in grid]
    for sample in _panel(size, counts):
        for n, g in zip(grid, states):
            g[sample[0][:n]].append(sample)
    values = [{} for _ in grid]
    for i in reversed(range(len(grid))):
        for prefix, group in states[i].items():
            rewards = [Fraction(0)]
            if sum(prefix) <= cuts[i]:
                rewards.append(
                    sum(
                        w * (fee + (size - grid[i] if k < target else -penalty))
                        for _, k, w in group
                    )
                )
            for j in range(i + 1, len(grid)):
                next_states = {s[: grid[j]] for s, _, _ in group}
                future = sum(values[j][s] for s in next_states)
                rewards.append(future - fee * sum(w for _, _, w in group))
            values[i][prefix] = max(rewards)
    return float(values[0][()])


def _enumerate(grid, policy, size, target, counts):
    saved = reads = misses = Fraction(0)
    for bits, k, w in _panel(size, counts):
        i = x = 0
        while x < target:
            j = policy[i][x]
            if j == 0:
                break
            if j == -1:
                reads -= w
                if k >= target:
                    misses += w
                else:
                    saved += w * (size - grid[i - 1])
                break
            reads += w
            i = j
            x = sum(bits[: grid[j - 1]])
    return [float(saved), float(reads), float(misses)]


class JumpTest(unittest.TestCase):
    def test_exhaustive(self):
        grid, cuts = [2, 4, 6], [0, 1, 2]
        for fee, penalty in [(0, 0), (0, 9), (1, 1), (1, 15), (20, 100)]:
            train = [0, 2, 2, 3, 5, 7]
            rule = fit(grid, cuts, train, 4, fee, penalty, size=8)
            result = evaluate(grid, cuts, rule, train, 4, size=8)
            best = _score(grid, cuts, 8, 4, train, fee, penalty)
            self.assertAlmostEqual(
                result["saved"] - fee * result["reads"] - penalty * result["misses"], best
            )
            for counts in (train, [1, 1, 3, 4, 8]):
                exact = _enumerate(grid, rule, 8, 4, counts)
                stats = evaluate(grid, cuts, rule, counts, 4, size=8)
                for key, value in zip(("saved", "reads", "misses"), exact):
                    self.assertAlmostEqual(stats[key], value)

    def test_charged_read_and_skipped_layer(self):
        grid, cuts = [2, 4, 6], [0, 1, 2]
        rule = [[2], [0, 0, 0], [-1, -1, 3, 0], [-1, -1, -1, 0]]
        result = evaluate(grid, cuts, rule, [0, 8], 4, size=8)
        self.assertAlmostEqual(result["saved"], 4)
        self.assertAlmostEqual(result["reads"], 1)
        self.assertEqual(result["misses"], 0)
        result = evaluate(grid, cuts, rule, [3, 4, 5], 4, size=8)
        exact = _enumerate(grid, rule, 8, 4, [3, 4, 5])
        for key, value in zip(("saved", "reads", "misses"), exact):
            self.assertAlmostEqual(result[key], value)

    def test_certified_risk(self):
        # For K >= 6 and N=12, only X_5=0 can reject on this grid.
        # Its maximum probability is binom(6,5)/binom(12,5) < 1%.
        grid, cuts = [3, 5, 7, 9], [-1, 0, 0, 2]
        rule = fit(grid, cuts, [0, 2, 3, 6, 7], 6, 0.05, 1, size=12)
        for k in range(6, 13):
            result = evaluate(grid, cuts, rule, [k], 6, size=12)
            self.assertLessEqual(result["misses"], 0.01)
            exact = _enumerate(grid, rule, 12, 6, [k])
            self.assertAlmostEqual(result["misses"], exact[2])

    def test_empty_and_tie(self):
        self.assertEqual(fit([], [], [1], 4, 0, 0, size=8), [[0]])
        self.assertEqual(fit([2, 4], [0, 1], [], 4, 0, 0, size=8), [[0], [0] * 3, [0] * 4])
        rule = fit([2, 4], [0, 1], [8], 4, 0, 0, size=8)
        self.assertEqual(rule[0], [2])
        self.assertEqual(rule[1][:2], [0, 0])
        self.assertEqual(rule[2], [0] * 4)

    def test_invalid(self):
        for grid, cuts in [([2, 2], [0, 1]), ([1, 4], [0, 4]), ([1], [2]), ([8], [1]), ([0], [0])]:
            with self.assertRaises(ValueError):
                fit(grid, cuts, [4], 4, 1, 1, size=8)
        for rule in [[[-1], [0, 0, 0]], [[1], [1, 0, 0]], [[1], [0, -1, 0]], [[2], [0, 0, 0]]]:
            with self.assertRaises(ValueError):
                evaluate([2], [0], rule, [1], 4, size=8)
        with self.assertRaises(ValueError):
            fit([1], [0], [5], 4, -1, 2, size=8)
        with self.assertRaises(ValueError):
            fit([2], [0], [5], 4, 2, 1, size=8)
