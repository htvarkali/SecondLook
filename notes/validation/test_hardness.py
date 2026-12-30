"""Finite checks of the Set Cover reduction, independent of the timing study."""

import unittest
from functools import reduce
from itertools import combinations, product
from operator import or_

if __package__:
    from .certify import Problem
else:
    from certify import Problem


def reduction(n, sets, k, *, full_grid=False):
    """The sets are n-bit masks. Keep calendar times unchanged when pruning."""
    early = tuple(t for t in range(1, k + 2) for _ in range(n))
    count = len(early)
    cost = count * (k + 3)
    late = {cost + i: mask for i, mask in enumerate(sets, 1)}
    fillers = count * (cost + len(sets) + k + 1)
    horizon = cost + fillers * (k + 1) + 1
    grid = range(horizon + 1) if full_grid else (*range(k + 2), *late, horizon)
    problem = Problem(grid, early + (horizon,) * fillers, 1, 1)
    negatives = {
        (i, t)
        for i, h in enumerate(early)
        for t in grid
        if h < t < horizon and (late.get(t, 0) & (1 << (i % n))) == 0
    }
    return problem, negatives


def covers(n, sets, k):
    # Extend any smaller cover with arbitrary remaining sets.
    return any(reduce(or_, selected, 0) == (1 << n) - 1 for selected in combinations(sets, k))


def brute_force(problem, negatives):
    """Direct first observed hit on each row, grouping identical terminal rows."""
    horizon = problem.grid[-1]
    fillers = problem.hits.count(horizon)
    early = problem.hits[:-fillers]

    def work(plan):
        total = fillers * (horizon + len(plan))
        for i, first in enumerate(early):
            # Every plan must hit by H in the optimistic completion.
            total += next(
                t + j for j, t in enumerate(plan, 1) if t >= first and (i, t) not in negatives
            )
        return total

    interior = problem.grid[1:-1]
    reference = work(problem.support)
    return min(
        (len(problem.hits) * (work(plan) - reference), plan)
        for r in range(len(interior) + 1)
        for chosen in combinations(interior, r)
        for plan in [(0, *chosen, horizon)]
    )


class TestHardness(unittest.TestCase):
    def check_instance(self, n, sets, k):
        problem, negatives = reduction(n, sets, k)
        horizon = problem.grid[-1]
        self.assertEqual(problem.solves, len(problem.hits))
        self.assertFalse(any(t == horizon for _, t in negatives))
        self.assertEqual(problem.support, (*range(k + 2), horizon))
        result = problem.separate(negatives)
        self.assertEqual((result.gap, result.schedule), brute_force(problem, negatives))
        self.assertEqual(result.gap < 0, covers(n, sets, k))
        if result.gap < 0:
            self.assertLessEqual(len(result.schedule) - 2, k)
            chosen = [
                mask for t, mask in zip(problem.grid[k + 2 : -1], sets) if t in result.schedule
            ]
            self.assertEqual(reduce(or_, chosen, 0), (1 << n) - 1)

    def test_small_set_systems(self):
        for n, m in product((1, 2), (1, 2, 3)):
            for sets in product(range(1 << n), repeat=m):
                for k in range(1, m + 1):
                    with self.subTest(n=n, sets=sets, k=k):
                        self.check_instance(n, sets, k)

    def test_overlapping_and_disjoint_sets(self):
        for sets in ((3, 5, 6), (1, 2, 4), (0, 3, 3)):
            for k in (1, 2, 3):
                with self.subTest(sets=sets, k=k):
                    self.check_instance(3, sets, k)

    def test_two_singletons_with_one_slot(self):
        """Negative case proposed by Claude. No single set covers both elements."""
        p, negatives = reduction(2, (1, 2), 1, full_grid=True)
        self.assertEqual(p.grid[-1], 177)
        self.assertEqual(p.separate(negatives).gap, 0)

    def test_unit_grid_pruning(self):
        # Run separation, never full mask enumeration, on the 54-point grid.
        for sets in ((0,), (1,)):
            full, cells = reduction(1, sets, 1, full_grid=True)
            compact, pruned = reduction(1, sets, 1)
            self.assertEqual(full.grid, tuple(range(54)))
            self.assertEqual(full.work, compact.work)
            result = full.separate(cells)
            expected = compact.separate(pruned)
            self.assertEqual(result.gap, expected.gap)
            self.assertEqual(result.schedule, expected.schedule)


if __name__ == "__main__":
    unittest.main()
