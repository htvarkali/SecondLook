"""Independent tiny-tree checks using explicit binary populations."""

from fractions import Fraction as F
from itertools import product
from math import comb
from unittest import TestCase

from commitment import bound
from frontier import exact_upper, masses, objective


def enumerate_tree(size, target, grid, counts, fee, penalty, price, limit):
    words = list(product((0, 1), repeat=size))
    weights = {
        word: F(counts.count(sum(word)), len(counts) * comb(size, sum(word))) for word in words
    }
    null = {word: F(int(sum(word) == target), comb(size, target)) for word in words}

    def decision(prefix, options):
        here = [w for w in words if w[: len(prefix)] == prefix]

        def reward(word):
            return size - len(prefix) if sum(word) < target else -penalty

        reject = sum(weights[w] * reward(w) - price * null[w] for w in here)

        def buy(n):
            more = tuple(k for k in grid if k > n)
            return -fee * sum(weights[w] for w in here) + sum(
                decision(prefix + suffix, more)
                for suffix in product((0, 1), repeat=n - len(prefix))
            )

        # First prefix is free. Finishing adds one last read, rejecting does not.
        finish = -fee * sum(weights[w] for w in here)
        return max([finish, reject] + [buy(n) for n in options])

    ans = {(0, 0): price * limit}
    for n in grid:
        for m in [0] + [k for k in grid if k > n]:
            ans[n, m] = price * limit + sum(
                decision(bits, [m] if m else []) for bits in product((0, 1), repeat=n)
            )
    return ans


class CommitmentTest(TestCase):
    def test_strict_separation(self):
        args = 8, 7, [2, 3, 4], [2] * 10 + [7], 1, 100
        weights = masses(*args[:4])
        choices = [[1], [-1, 2, 3], [-1, -1, 3, 0], [-1, -1, -1, 0, 0]]
        lower, risk = objective(*args, weights, choices)
        self.assertEqual((lower, risk), (F(1307, 308), 0))
        self.assertEqual(exact_upper(*args, weights, 0), lower)
        scored = bound(*args, 0)
        self.assertEqual(scored, enumerate_tree(*args, 0, F(1, 100)))
        self.assertEqual(max(scored, key=scored.get), (3, 4))
        self.assertEqual(lower - max(scored.values()), F(1, 56))

    def test_all_sizes_family(self):
        for n in range(8, 33):
            count = comb(n, 2)
            args = n, n - 1, [2, 3, 4], [2] * count + [n - 1], 1, n**4
            weights = masses(*args[:4])
            choices = [[1], [-1, 2, 3], [-1, -1, 3, 0], [-1, -1, -1, 0, 0]]
            lower, risk = objective(*args, weights, choices)
            self.assertEqual(risk, 0)
            self.assertEqual(exact_upper(*args, weights, 0), lower)
            values = bound(*args, 0)
            self.assertEqual(max(values, key=values.get), (2, 3))
            self.assertEqual(lower - max(values.values()), F(n + 1, n * (count + 1)))

    def test_nonzero_price(self):
        args = 7, 3, [1, 2, 4, 6], [0, 1, 1, 2, 5], 1, 3, F(13, 8), F(1, 5)
        self.assertEqual(bound(*args), enumerate_tree(*args))

    def test_invalid_multiplier_or_risk(self):
        for p, a in ((-1, F(1, 2)), (0, 0), (0, 1), (0.5, F(1, 2))):
            with self.assertRaises(ValueError):
                bound(4, 2, [1, 2], [1], 1, 1, p, a)
