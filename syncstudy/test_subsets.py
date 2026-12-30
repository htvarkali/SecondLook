"""Synthetic-only comparisons of batched and individual schedule scoring."""

import unittest

import numpy as np

from jump import evaluate
from subsets import schedule, scores


class SubsetTest(unittest.TestCase):
    def test_all_masks(self):
        for grid, cuts, size, target in [
            ([], [], 5, 2),
            ([1, 2, 3], [-1, -1, -1], 5, 4),
            ([1, 3, 6], [-1, 0, 2], 7, 4),
            ([1, 3, 4, 6], [0, 1, 2, 2], 8, 3),
            ([1, 2, 5, 8], [0, 1, 4, 6], 9, 8),
            ([2, 3, 4, 7], [0, 0, 0, 0], 8, 1),
            ([1, 3, 5], [1, 2, 3], 7, 7),
        ]:
            counts = list(range(size + 1)) + [0, target, target]
            result = scores(grid, cuts, counts, target, size)
            self.assertEqual(result.shape, (2 ** len(grid), 3))
            for mask, row in enumerate(result):
                policy = schedule(grid, cuts, target, mask)
                actual = evaluate(grid, cuts, policy, counts, target, size)
                np.testing.assert_allclose(
                    row, [actual[k] for k in ("saved", "reads", "misses")], atol=1e-11
                )

    def test_read_accounting(self):
        # All wrong rejects immediately, all correct bypasses after one read.
        grid, cuts = [1, 2, 4], [0, 0, 1]
        table = scores(grid, cuts, [0, 6], 3, 6)
        np.testing.assert_allclose(table[0], [0, 0, 0])
        np.testing.assert_allclose(table[1], [5, 1, 0])
        np.testing.assert_allclose(table[4], [2, 1, 0])
        # Mask 5 visits 1 and 4. At 1 correct the next cutoff is still attainable.
        np.testing.assert_allclose(table[5], [5, 2, 0])
        np.testing.assert_allclose(table[6], [4, 1, 0])
        self.assertEqual(schedule(grid, cuts, 3, 5)[1], [-1, 3])
        self.assertEqual(schedule(grid, cuts, 3, 6)[2], [-1, 3, 0])

    def test_disabled(self):
        table = scores([1, 3], [-1, 1], [1, 2, 4], 3, 5)
        np.testing.assert_array_equal(table[0::2], table[1::2])
        self.assertEqual(schedule([1, 3], [-1, 1], 3, 1)[0], [0])
        np.testing.assert_array_equal(scores([1], [0], [], 2, 5), np.zeros((2, 3)))

    def test_invalid(self):
        for mask in (-1, 4, 1.0, True):
            with self.assertRaises(ValueError):
                schedule([1, 2], [0, 1], 3, mask)
        for grid, cuts in [([1, 1], [0, 0]), ([1, 2], [1, 0]), ([1], [2]), ([1, 2], [0])]:
            with self.assertRaises(ValueError):
                scores(grid, cuts, [1], 3, 5)
            with self.assertRaises(ValueError):
                schedule(grid, cuts, 3, 1)
