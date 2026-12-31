"""Synthetic dense score traces only. No datasets, native calls or fitting."""
import unittest

import numpy as np

from cost9 import Trace, price


def panel(margins):
    """Class zero is correct on a zero margin, including a three-way tie."""
    scores = np.zeros((*np.shape(margins), 3))
    scores[:, :, 0] = margins
    return scores, np.zeros(scores.shape[1], dtype=np.int32)


class CostTests(unittest.TestCase):
    def test_ties_then_success_on_ranking_step(self):
        labels = np.array([0, 1, 0, 1, 0], dtype=np.int32)
        scores = np.zeros((3, 5, 2))
        scores[1, 1, 1] = 1
        # Step one rejects on the second mistake. A pass visits the last
        # partial tile too and returns before the scheduled permutation.
        result = price(scores, labels, np.int32(4), 1, (2, 8, 2), False, 264)
        self.assertEqual(result, dict(seen=9, dense=5, pairs=64, propagated=32,
                                      hit=2, correct=4, purchases=4, tiles=5,
                                      sorted_rows=0))
        self.assertTrue(all(type(v) is int for v in result.values()))

    def test_ranking_resets_gram_and_preserves_ages(self):
        scores, labels = panel([[1, 1, -1, 1, -1], [2, 0, -1, -3, -1],
                                [1, 1, -1, 1, 1], [1, 1, 1, 1, 1]])
        original = scores.copy()
        trace = Trace(scores, labels)
        # At step two rows 2 and 4 tie. The new order puts row 2 in the
        # first tile. Purchases cover 4*3 + 2*2 + 3*2 row-updates.
        self.assertEqual(trace.order(2).tolist(), [3, 2, 4, 1, 0])
        for source in (trace, scores, trace):
            result = price(source, labels, 5, 1, (2, 4, 2), False, 264)
            self.assertEqual(result, dict(seen=16, dense=5, pairs=176, propagated=112,
                                          hit=4, correct=5, purchases=9, tiles=9,
                                          sorted_rows=5))
        np.testing.assert_array_equal(scores, original)

    def test_revisit_after_one_skipped_tile(self):
        scores, labels = panel([[1, 1, -1], [-1, 1, 1], [1, 1, -1],
                                [1, 1, -1], [1, 1, 1]])
        trace = Trace(scores, labels)
        # All five checks visit the first two rows. The third row skips
        # check two. Only the one-step cache has to rebuild that row.
        for horizon, dense, pairs, buys in [(1, 4, 80, 10), (2, 3, 96, 6),
                                            (128, 3, 96, 11), (0, 14, 0, 0)]:
            with self.subTest(horizon=horizon):
                result = price(trace, labels, 3, 1, (2, horizon, 0), False, 136)
                self.assertEqual(result, dict(seen=14, dense=dense, pairs=pairs,
                                              propagated=pairs, hit=5, correct=3,
                                              purchases=buys, tiles=9, sorted_rows=0))
        for block, tiles in [(0, 5), (2, 10)]:
            result = price(trace, labels, 3, 1, (block, 0, 0), True, 136)
            self.assertEqual((result["seen"], result["dense"], result["tiles"]),
                             (15, 15, tiles))

    def test_stride_ignores_passes_and_truncates_prefetch(self):
        scores, labels = panel(np.ones((17, 3)))
        scores[3::4, 0, 0] = -1
        # Four checks. Prefetch widths are eight and five updates, even
        # though the final update falls between checks.
        result = price(scores, labels, 3, 4, (0, 8, 0), False, 136)
        self.assertEqual(result, dict(seen=12, dense=3, pairs=312, propagated=288,
                                      hit=0, correct=0, purchases=6, tiles=4,
                                      sorted_rows=0))

    def test_rebuild_at_equal_price_and_no_terminal_permutation(self):
        scores, labels = panel(-np.ones((16, 3)))
        # At d=128, applying 64 examples costs exactly one rebuild.
        for d, dense, pairs in [(128, 6, 0), (136, 3, 192)]:
            result = price(scores, labels, 3, 8, (0, 128, 16), False, d)
            self.assertEqual((result["dense"], result["pairs"], result["sorted_rows"]),
                             (dense, pairs, 0))

    def test_impossible_target_still_visits_first_tile(self):
        scores, labels = panel(np.ones((192, 9)))
        result = price(scores, labels, 10, 4, (4, 0, 0), False, 264)
        self.assertEqual((result["seen"], result["tiles"], result["hit"]), (192, 48, 0))

    def test_reject_incomplete_or_inconsistent_inputs(self):
        scores, labels = panel(np.ones((4, 3)))
        trace = Trace(scores, labels)
        with self.assertRaises(ValueError):
            price(trace, labels + 1, 3, 1, (2, 0, 0), False, 264)
        with self.assertRaises(ValueError):
            price(trace, labels, 3, 2, (2, 8, 1), False, 264)
        scores[0, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            Trace(scores, labels)


if __name__ == "__main__":
    unittest.main()
