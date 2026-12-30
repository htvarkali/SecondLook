"""Finite cache checks using explicit subsets, allocations and permutations."""

import unittest
from collections import Counter
from fractions import Fraction
from itertools import combinations, permutations, product
from math import comb

from cache_risk import balanced_curve, occupancy_curve


def miss(assignment, subset, p):
    return p ** len({assignment[i] for i in subset})


def average(values):
    values = list(values)
    return sum(values, Fraction(0)) / len(values)


def loads(assignment, slots):
    freq = Counter(assignment)
    return tuple(freq[b] for b in range(slots))


def balanced_assignments(times, slots):
    for assignment in product(range(slots), repeat=times):
        n = loads(assignment, slots)
        if max(n) - min(n) <= 1:
            yield assignment


class CacheTests(unittest.TestCase):
    def test_every_short_allocation_and_subset_size(self):
        p = Fraction(1, 5)
        for times in range(1, 6):
            for slots in range(1, 5):
                optimum = balanced_curve(times, slots, p)
                for assignment in product(range(slots), repeat=times):
                    counts = loads(assignment, slots)
                    expected = occupancy_curve(counts, p)
                    for q in range(times + 1):
                        subsets = combinations(range(times), q)
                        direct = average(miss(assignment, subset, p) for subset in subsets)
                        self.assertEqual(direct, expected[q])
                        self.assertGreaterEqual(direct, optimum[q])
                uniform = list(balanced_assignments(times, slots))
                for q in range(times + 1):
                    for subset in combinations(range(times), q):
                        value = average(miss(a, subset, p) for a in uniform)
                        self.assertEqual(value, optimum[q])

    def test_all_three_image_correctness_sets_and_permutation_pairs(self):
        # For at least 2 hits on 3 images, screen rejects if first image fails.
        # Enumerate every triplet of qualifying correctness vectors. Every
        # fixed assignment is allowed. Permutations are iid with replacement.
        p = Fraction(1, 3)
        panels = [x for x in product([0, 1], repeat=3) if sum(x) >= 2]
        caches = list(product(permutations(range(3)), repeat=2))
        self.assertEqual(len(caches), 36)
        for assignment in product(range(2), repeat=3):
            highest = Fraction(0)
            for rows in product(panels, repeat=3):
                losses = sum(
                    all(row[cache[b][0]] == 0 for row, b in zip(rows, assignment))
                    for cache in caches
                )
                risk = Fraction(losses, len(caches))
                highest = max(highest, risk)
                if rows == ((1, 1, 0),) * 3:
                    self.assertEqual(risk, miss(assignment, range(3), p))
            self.assertEqual(highest, miss(assignment, range(3), p))

    def test_weighted_arbitrary_prefix_order(self):
        p = Fraction(1, 100)
        weights = [1, 6, 3]
        bound = sum(w * x for w, x in zip(weights, balanced_curve(4, 3, p)[1:]))
        orders = list(permutations(range(4), 3))

        def score(assignment, order):
            return sum(w * miss(assignment, order[:i], p) for i, w in enumerate(weights, 1))

        for assignment in product(range(3), repeat=4):
            self.assertGreaterEqual(average(score(assignment, x) for x in orders), bound)
        for order in orders:
            self.assertEqual(average(score(a, order) for a in balanced_assignments(4, 3)), bound)

    def test_chronological_qualifying_prefix_counterexample(self):
        for p in (Fraction(1, 100), Fraction(1, 2), Fraction(9, 10)):

            def worst(assignments):
                return max(
                    average(sum(miss(a, q[:j], p) for j in (1, 2, 3)) for a in assignments)
                    for q in combinations(range(4), 3)
                )

            balanced = worst(list(balanced_assignments(4, 3)))
            distinct_first = worst([(0, 1, 2, last) for last in range(3)])
            self.assertEqual(balanced - distinct_first, p * (1 - p) ** 2 / 6)

    def test_calendar_prefix_counterexample(self):
        p = Fraction(1, 100)

        def worst(assignments):
            return max(
                average(
                    sum(miss(a, [i for i in q if i < t], p) for t in range(1, 5))
                    for a in assignments
                )
                for q in combinations(range(4), 3)
            )

        balanced = worst(list(balanced_assignments(4, 3)))
        distinct_first = worst([(0, 1, 2, 0)])
        self.assertEqual(distinct_first, 1 + p + p**2 + p**3)
        self.assertEqual(balanced, sum(balanced_curve(4, 3, p)[:4]))
        self.assertGreater(balanced, distinct_first)

    def test_large_exact_and_endpoints(self):
        p = Fraction(1, 100)
        for b in (1, 2, 4, 8, 16):
            curve = balanced_curve(16, b)
            self.assertEqual(curve[0], 1)
            self.assertEqual(curve[1], p)
            collision = Fraction(b * comb(16 // b, 2), comb(16, 2))
            self.assertEqual(curve[2], p**2 + collision * p * (1 - p))
            self.assertEqual(curve[16], p**b)
        self.assertEqual(balanced_curve(3, 5, 0), (1, 0, 0, 0))
        self.assertEqual(balanced_curve(3, 5, 1), (1, 1, 1, 1))
        for args in ((0, 1), (1, 0), (1, False), (2, 2, 0.01), (2, 2, -1)):
            with self.assertRaises(ValueError):
                balanced_curve(*args)
        for counts in ([], [1, -1], [3, None]):
            with self.assertRaises(ValueError):
                occupancy_curve(counts)


if __name__ == "__main__":
    unittest.main()
