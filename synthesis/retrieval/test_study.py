import itertools
import unittest

import numpy as np

from study import ARMS, STEPS, EVAL, orders, first_costs, partition, validation_target


class TestSelection(unittest.TestCase):
    def test_orders(self):
        k = len(ARMS)
        rows = orders()
        self.assertEqual(len(rows), len(EVAL))
        for start in (0, k):
            square = rows[start:start+k]
            for col in zip(*square):
                self.assertCountEqual(col, ARMS)
            adjacent = [ab for row in square for ab in zip(row, row[1:])]
            self.assertCountEqual(adjacent, itertools.permutations(ARMS, 2))

    def test_masks(self):
        rng = np.random.default_rng(629)
        tr, sc = rng.integers(10, 100, size=(2, 5, 7))
        p = rng.integers(0, 2, size=tr.shape)
        masks = np.arange(1, 1 << 7)
        cost, hits = first_costs(tr, sc, p, masks)
        for i, m in enumerate(masks):
            total = passed = 0
            for t, s, outcome in zip(tr, sc, p):
                for j in range(len(t)):
                    total += t[j]
                    if m >> j & 1:
                        total += s[j]
                        if outcome[j]:
                            passed += 1
                            break
            self.assertEqual((cost[i], hits[i]), (total, passed))

    def test_path(self):
        grid = [0, 64, 128, 512, 1024, 2048]
        trajectories = [[2000, 700, 510, 49, 33, 20], [2000, 200, 80, 42, 30, 25]]
        for outer, single in itertools.product((True, False), repeat=2):
            prices = []
            for mask in range(1 << (len(grid)-2)):
                cuts = [g for j, g in enumerate(grid[1:-1]) if mask >> j & 1] + grid[-1:]
                if single and len(cuts)>2:
                    continue
                price = 0
                for rows in trajectories:
                    last = 0
                    for end in cuts:
                        remaining = rows[grid.index(last)]
                        if remaining < 45 and outer:
                            break
                        price += remaining * (end-last+64) + 32768
                        last = end
                prices.append((price, cuts))
            self.assertEqual(partition(trajectories, 45, grid, outer, single), min(prices)[1])

    def test_transfer(self):
        self.assertEqual(validation_target({'threshold': [5, 16]}, 33), 11)
        self.assertEqual(validation_target({'threshold': [5, 16]}, 32), 10)
        self.assertEqual(STEPS, 16)


if __name__ == '__main__':
    unittest.main()
