"""Small synthetic comparisons against explicit inspection of every binary ordering."""

from fractions import Fraction
from itertools import combinations
from math import comb
from unittest import TestCase

import jump
import numpy as np
import roster
import subsets


def brute(grid, cuts, counts, target, size, mask):
    saved = reads = misses = Fraction(0)
    use = [i for i in range(len(grid)) if cuts[i] >= 0 and mask & (1 << i)]
    for k in counts:
        weight = Fraction(1, comb(size, k))
        for correct in combinations(range(size), k):
            for i in use:
                x = sum(j < grid[i] for j in correct)
                if x <= cuts[i]:
                    if k < target:
                        saved += (size - grid[i]) * weight
                    else:
                        misses += weight
                    break
                reads += weight
                if x > cuts[use[-1]]:
                    break
    return list(map(float, (saved, reads, misses)))


class AuditTest(TestCase):
    def test_fixed_and_adaptive(self):
        for grid, cuts, target in [
            ([1, 3, 4, 6], [0, 0, 1, 2], 3),
            ([1, 2, 5, 7], [-1, 0, 1, 4], 5),
            ([1, 3], [-1, -1], 2),
            ([2, 5, 6], [1, 3, 4], 6),
            ([1, 2, 4], [0, 0, 0], 1),
        ]:
            paths = ([0, 0, 1, 2, 6, 7, 8], list(range(9)))
            data = roster.layers(grid, paths, target, 8)
            part = roster._component(grid, cuts, paths, target, data, jump, subsets, 8)
            self.assertEqual(part[0]["masks"], 1 << len(grid))
            _, stats = roster.fixed_forward(grid, cuts, paths, data, 8)
            for i, path in enumerate(paths):
                for mask, row in enumerate(stats[i]):
                    np.testing.assert_allclose(
                        row, brute(grid, cuts, path, target, 8, mask), atol=1e-10
                    )
            for fee, penalty in [(0, 0), (0.1, 0.1), (3, 12)]:
                policy = jump.fit(grid, cuts, paths[0], target, fee, penalty, size=8)
                direct = np.array(
                    [
                        list(jump.evaluate(grid, cuts, policy, path, target, 8).values())
                        for path in paths
                    ]
                )
                np.testing.assert_allclose(
                    roster.adaptive_forward(grid, policy, paths, data, 8), direct, atol=1e-10
                )

    def test_all_mixture_pairs(self):
        grid = [2, 4, 6]
        paths = ([0, 1, 2, 4, 5, 6, 7], [0, 0, 3, 3, 5, 5, 8])
        data = roster.layers(grid, paths, 5, 8)
        parts = [
            roster._component(grid, cuts, paths, 5, data, jump, subsets, 8)
            for cuts in ([0, 1, 2], [0, 2, 3])
        ]
        for p in (0, 0.25, 0.62, 1):
            info = roster._mixture(parts, (p, 1 - p))
            pair = p * parts[0][2][1, :, None] + (1 - p) * parts[1][2][1, None, :]
            delta = info["adaptive_control_net"] - pair
            self.assertAlmostEqual(info["hindsight_control_net"], pair.max())
            self.assertEqual(info["adaptive_wins_pairs"], int(np.sum(delta > roster.TOL)))
            self.assertEqual(info["adaptive_ties_pairs"], int(np.sum(abs(delta) <= roster.TOL)))
            self.assertEqual(info["adaptive_losses_pairs"], int(np.sum(delta < -roster.TOL)))
