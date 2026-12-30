"""Check both boundaries exactly without the floating-point bridge implementation."""

from fractions import Fraction
from itertools import combinations
from math import comb
import unittest


def choose(n, k):
    return comb(n, k) if 0 <= k <= n else 0


def exact_regions(population, target, prior, grid, cuts, penalty, costs, credit):
    # Rebuild the joint prefix-and-panel probability from the full count.
    values = {}
    for i in reversed(range(len(grid))):
        n = grid[i]
        regions = []
        for x in range(n + 1):
            mass = {
                k: Fraction(w * choose(n, x) * choose(population - n, k - x), choose(population, k))
                for k, w in prior.items()
            }
            total = sum(mass.values())
            if not total:
                continue
            if x >= target:
                values[i, x] = 0
                regions.append(2)
                continue
            failure = sum(w for k, w in mass.items() if k < target)
            actions = [(0, 0)]
            if x <= cuts[i]:
                actions.append(
                    (
                        (failure * (population - n) - (total - failure) * penalty) / total + credit,
                        -1,
                    )
                )
            for j in range(i + 1, len(grid)):
                width = grid[j] - n
                continuation = 0
                for k, w in mass.items():
                    if not w:
                        continue
                    for z in range(width + 1):
                        num = choose(k - x, z) * choose(population - n - k + x, width - z)
                        if num:
                            continuation += (
                                w * Fraction(num, choose(population - n, width)) * values[j, x + z]
                            )
                actions.append((continuation / total - costs(i, j), j + 1))
            values[i, x], action = max(actions)
            regions.append({-1: 0, 0: 2}.get(action, 1))
        yield regions


class BoundaryTest(unittest.TestCase):
    def test_exact_regions(self):
        # Arbitrary priors, including missing counts, nonmonotone cuts,
        # zero prices, edge-dependent prices and replacement of the final read.
        for support in combinations(range(9), 3):
            prior = dict(zip(support, (2, 1, 3), strict=True))
            for cuts in ([0, 1, 3], [1, -1, 0]):
                for price, penalty, credit in [
                    (lambda i, j: 0, 0, 0),
                    (lambda i, j: (j + 2 * i) % 3, 9, 0),
                    (lambda i, j: 2, 2, 2),
                    (lambda i, j: 1, 12, 1),
                ]:
                    for regions in exact_regions(
                        8, 4, prior, [2, 4, 6], cuts, penalty, price, credit
                    ):
                        self.assertEqual(regions, sorted(regions), (support, cuts, penalty, credit))
