"""Small synthetic checks only. No development panels or training are needed."""

import json
import math
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import search
else:
    import search


def direct_cutoff(M, n, K, spend):
    """Count n-subsets rather than placements of K errors."""
    K = min(M, K)
    tail = 0
    for x in range(n, -1, -1):
        tail += math.comb(K, x) * math.comb(M - K, n - x)
        if 1000 * tail > spend * math.comb(M, n):
            return x + 1
    return 0


def reference(bits, order, permutations, target, prices, census, lengths, spends, abandon):
    size = bits.shape[1]
    cost = images = 0
    for perm in permutations:
        rest = [i for i in perm if i not in order[:census]]
        for row in bits:
            c = int(row[order[:census]].sum())
            k = min(size - census, size - target - c)
            left = 0
            for length, spend in zip(lengths, spends):
                cost += prices[length - left]
                left = length
                n = length - census
                x = int(row[rest[:n]].sum())
                if k < 0 or x >= direct_cutoff(size - census, n, k, spend):
                    if int(row.sum()) <= size - target:
                        cost += prices[size - left]
                        left = size
                    break
                if length == lengths[-1] or (abandon and x * (size - census) <= k * n):
                    cost += prices[size - left]
                    left = size
                    break
            images += left
    return cost, images


class SearchTests(unittest.TestCase):
    def test_all_small_tails(self):
        for M in range(19):
            for n in range(M + 1):
                for spend in (0, 1, 4, 10, 125, 500, 999, 1000):
                    self.assertEqual(
                        search.cutoffs(M, n, M + 2, spend),
                        tuple(direct_cutoff(M, n, k, spend) for k in range(M + 3)),
                    )

    def test_nontrivial_exact_boundary(self):
        # The top count has probability exactly 1/1000 at K=1.
        self.assertEqual(search.cutoffs(1000, 1, 2, 1), (1, 1, 2))
        self.assertEqual(search.cutoffs(1000, 999, 2, 1), (1, 2, 3))
        with self.assertRaises(ValueError):
            search.cutoffs(5, 6, 2, 1)

    @patch.object(search, "N", 24)
    def test_masked_charges_against_scalar_execution(self):
        rng = np.random.default_rng(371)
        bits = rng.integers(2, size=(16, 24)).astype(bool)
        bits[0] = False
        bits[1] = True
        bits[2] = np.arange(24) < 8
        permutations = [np.arange(24), rng.permutation(24), rng.permutation(24)]
        order = rng.permutation(24)
        grid = [8, 12, 20]
        prices = {n: n * n + 3 for n in range(1, 25)}
        for census in (0, 3, 7):
            for target in (2, 16, 22):
                masks = search._masks(bits.T, permutations, order, order.argsort(),
                                      24 - target, grid, census)
                for lengths, spends in [([8], [10]), (grid[:2], [6, 4]), (grid, [4, 3, 3])]:
                    for abandon in (False, True):
                        measured = search._score(lengths, spends, abandon, masks, prices,
                                                 len(permutations) * len(bits))
                        expected = reference(bits, order, permutations, target, prices,
                                             census, lengths, spends, abandon)
                        self.assertEqual(measured, expected)

    @patch.multiple(search, N=16, STEP=4, REPS=3, CENSUSES=(0, 1, 4))
    def test_fit_families_ties_and_reproducibility(self):
        inputs = (np.zeros((4, 16), dtype=bool), np.arange(16), 14,
                  {4: 4, 8: 8, 12: 12, 16: 16}, 431)
        result = search.fit(*inputs)
        self.assertEqual(result, search.fit(*inputs))
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        self.assertEqual(set(result), {"one", "multi", "priority_one", "priority_multi"})
        for policy in result.values():
            self.assertEqual(policy, dict(census=0, lengths=[4], spends=[10], abandon=False,
                                          predicted_ns=16.0, predicted_images=16.0))

    @patch.multiple(search, N=24, STEP=4, REPS=4, CENSUSES=(0, 3, 5))
    def test_census_can_win(self):
        bits = np.zeros((4, 24), dtype=bool)
        bits[:, :3] = True
        prices = {i: i for i in range(4, 25, 4)}
        result = search.fit(bits, np.arange(24), 22, prices, 839)
        self.assertEqual(result["priority_multi"]["census"], 3)
        self.assertEqual(result["priority_multi"]["predicted_images"], 4)
        self.assertLess(result["priority_multi"]["predicted_ns"], result["multi"]["predicted_ns"])
        with self.assertRaises(ValueError):
            search.fit(bits, np.ones(24, dtype=int), 22, prices, 839)
        with self.assertRaises(ValueError):
            search.fit(bits.astype(float), np.arange(24), 22, prices, 839)


if __name__ == "__main__":
    unittest.main()
