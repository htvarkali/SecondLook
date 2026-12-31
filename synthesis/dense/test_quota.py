"""Rational equalization and physical read tests for the dense quota policy."""
from fractions import Fraction
from itertools import product
from math import comb
import random
import unittest

import numpy as np

from quota import blocks, draw, law


def collect(old, bits, j, seed, block):
    search = blocks(old, len(bits), j, seed, block)
    groups = []
    ids = next(search)
    while True:
        groups.append(ids.tolist())
        try:
            ids = search.send(bits[ids])
        except StopIteration as done:
            return groups, done.value


def individual(old, bits, j, seed):
    """Direct item-level order from a full vector of synthetic observations."""
    rng = np.random.Generator(np.random.PCG64(seed))
    inside = rng.permutation(old).tolist()
    outside = rng.permutation(sorted(set(range(len(bits))) - set(old))).tolist()
    positions = np.flatnonzero(bits[outside])
    cut = (positions[j-1]+1 if j <= len(positions) else len(outside)) if j else 0
    order = outside[:cut]+inside+outside[cut:]
    hits = np.flatnonzero(bits[order])
    return order if len(hits) < len(old) else order[:hits[len(old)-1]+1]


class QuotaTests(unittest.TestCase):
    def test_equalization(self):
        for k, m in product(range(1, 9), range(9)):
            for d in range(min(k, m)+1):
                cdf = law(k, m, d)
                self.assertEqual(len(cdf), d+1)
                self.assertEqual(cdf, sorted(cdf))
                self.assertTrue(all(isinstance(x, int) and x >= 0 for x in cdf))
                tails = [1] + [1-Fraction(x, cdf[-1]) for x in cdf]
                weights = [comb(k, a)*comb(m, a) for a in range(d+1)]
                means = [Fraction(a*(m+1), a+1) for a in range(d+1)]
                extra = sum(w*x for w,x in zip(weights, means))/sum(weights)
                for a, mean in enumerate(means):
                    saving = Fraction(a, k-a+1) * tails[a]
                    charge = (m-mean)*tails[a+1]
                    self.assertEqual(mean-saving+charge, extra)

    def test_draw_large_population(self):
        cdf = law(3500, 9000, 128)
        for seed in range(25):
            t = random.Random(seed).randrange(cdf[-1])
            self.assertEqual(draw(cdf, seed), sum(v <= t for v in cdf))

    def test_exhaustive_chunk_overshoot(self):
        for n in range(1, 7):
            for k in range(1, n+1):
                old = np.arange(n-1, n-k-1, -1)
                for j in range(min(k, n-k)+1):
                    for assignment in product((0, 1), repeat=n):
                        bits = np.array(assignment, dtype=np.uint8)
                        path = individual(old, bits, j, 421)
                        for size in (1, 2, 4):
                            chunks, witness = collect(old, bits, j, 421, size)
                            order = sum(chunks, [])
                            self.assertEqual(len(set(order)), len(order))
                            self.assertLessEqual(len(order), len(path)+2*(size-1))
                            if size == 1:
                                self.assertEqual(order, path)
                            for chunk in chunks:
                                self.assertTrue(1 <= len(chunk) <= size)
                                self.assertEqual(len({i in old for i in chunk}), 1)
                            hits = [i for i in order if bits[i]]
                            if sum(assignment) >= k:
                                self.assertEqual(witness.tolist(), hits[:k])
                                self.assertLess(sum(bits[order[:-len(chunks[-1])]]), k)
                            else:
                                self.assertIsNone(witness)
                                self.assertEqual(sorted(order), list(range(n)))

    def test_malformed_inputs(self):
        for args in ((0, 2, 0), (2, -1, 0), (2, 1, 2), (2, 1, -1)):
            with self.assertRaises(ValueError):
                law(*args)
        for old in ([0, 0], [0, 5], [-1, 2], [1.5], []):
            with self.assertRaises(ValueError):
                next(blocks(old, 5, 0, 0))
        for answer in ([2, 0], [1], [0, 0, 1], [-1, 0]):
            sequence = blocks([1, 2], 6, 0, 0)
            next(sequence)
            with self.assertRaises(ValueError):
                sequence.send(np.array(answer))


if __name__ == "__main__":
    unittest.main()
