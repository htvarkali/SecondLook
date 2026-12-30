"""Exhaustive tiny ordered-string tests for the flexible stopping comparator."""

import itertools
import unittest
from collections import defaultdict
from fractions import Fraction
from math import comb

import flexible
import jump
import numpy as np


def exact_score(grid, cuts, mask, counts, target, fee, penalty, size):
    """Maximize directly over every observable history under the selected order."""
    keep = [i for i in range(len(grid)) if mask & (1 << i)]
    states = [defaultdict(list) for _ in range(len(keep) + 1)]
    lengths = [0] + [grid[i] for i in keep]
    bounds = [-1] + [cuts[i] for i in keep]
    for k in counts:
        weight = Fraction(1, comb(size, k))
        for positions in itertools.combinations(range(size), k):
            bits = tuple(int(j in positions) for j in range(size))
            for group, n in zip(states, lengths, strict=True):
                group[bits[:n]].append((bits, k, weight))
    values = {}
    for i in reversed(range(len(states))):
        current = {}
        for prefix, rows in states[i].items():
            options = [Fraction(0)]
            if sum(prefix) <= bounds[i]:
                options.append(
                    sum(
                        w * (fee + (size - lengths[i] if k < target else -penalty))
                        for _, k, w in rows
                    )
                )
            if i < len(keep):
                future = {bits[: lengths[i + 1]] for bits, _, _ in rows}
                options.append(
                    sum(values[key] for key in future) - fee * sum(w for _, _, w in rows)
                )
            current[prefix] = max(options)
        values = current
    return float(values[()])


class FlexibleTest(unittest.TestCase):
    def test_all_schedules(self):
        paths = ([0, 1, 1, 3, 4, 6, 8], [0, 2, 4, 4, 5, 7])
        for grid, cuts, target in [
            ([1, 3, 5, 7], [-1, 0, 1, 2], 4),
            ([2, 4, 6], [0, 1, 3], 5),
            ([1, 2], [0, 0], 1),
        ]:
            for h, r in [(0, 0), (1, 8), (3, 3), (10, 50)]:
                totals, actions = flexible.optimize(grid, cuts, paths, target, h, r, 8)
                for mask, pair in enumerate(totals):
                    expected = exact_score(grid, cuts, mask, paths[0], target, h, r, 8)
                    self.assertAlmostEqual(expected, flexible.net(pair[0], h, r))
                    policy = flexible.expand(grid, target, mask, actions)
                    for path, row in zip(paths, pair, strict=True):
                        v = jump.evaluate(grid, cuts, policy, path, target, 8)
                        np.testing.assert_allclose(row, list(v.values()), atol=1e-10)

    def test_continue_when_already_eligible(self):
        grid = [1, 7]
        _, actions = flexible.optimize(grid, [0, 2], ([3, 4],), 4, 0, 9, 8)
        rule = flexible.expand(grid, 4, 3, actions)
        self.assertEqual(rule[0], [1])
        self.assertEqual(rule[1][0], 2)
        self.assertEqual(rule[2][2], -1)

    def test_disabled_information_read_and_development_isolation(self):
        grid = [1, 7]
        cuts = [-1, 0]
        a, aa = flexible.optimize(grid, cuts, ([0, 8], [8, 8]), 4, 0.25, 8, 8)
        b, bb = flexible.optimize(grid, cuts, ([0, 8], [0, 0]), 4, 0.25, 8, 8)
        self.assertEqual(flexible.expand(grid, 4, 3, aa)[1][:2], [2, 0])
        for u, v in zip(aa, bb, strict=True):
            np.testing.assert_array_equal(u, v)
        np.testing.assert_allclose(a[:, 0], b[:, 0])
        self.assertAlmostEqual(flexible.net(a[3, 0], 0.25, 8), 0.5)

    def test_empty_and_pricing(self):
        totals, actions = flexible.optimize([], [], ([1, 2], [2]), 3, 1, 4, 8)
        np.testing.assert_array_equal(totals, 0)
        self.assertEqual(flexible.expand([], 3, 0, actions), [[0]])
        with self.assertRaises(ValueError):
            flexible.optimize([2], [0], ([1],), 3, 2, 1, 8)
        with self.assertRaises(ValueError):
            flexible.expand([], 3, 1, actions)
