"""Compare the dynamic program to full enumeration on small games."""

import unittest
from fractions import Fraction as F
from itertools import combinations_with_replacement

from rank_risk import envelope


def risk(table, seq, gamma):
    n = len(seq)
    losses = []
    for i in seq:
        rank = sum(x <= i for x in seq)
        losses.append(table[i][rank - 1] if i < len(table) else 0)
    remaining = F(1)
    total = F(0)
    for loss in sorted(losses, reverse=True):
        mass = min(remaining, F(gamma, n))
        total += mass * loss
        remaining -= mass
    return total


class Risk(unittest.TestCase):
    def test_brute_force(self):
        for n in range(1, 7):
            for t in range(1, 5):
                table = [[F((4 * i + j * j + i * j) % 9, 8) for j in range(n)] for i in range(t)]
                for gamma in {1, n, F(n + 1, 2)}:
                    target = max(
                        risk(table, s, gamma)
                        for s in combinations_with_replacement(range(t + 1), n)
                    )
                    best, counts = envelope(table, gamma)
                    witness = [i for i, k in enumerate(counts) for _ in range(k)]
                    self.assertEqual((len(counts), len(witness)), (t + 1, n))
                    self.assertEqual(best, target)
                    self.assertEqual(risk(table, witness, gamma), best)

    def test_ties_and_shift(self):
        # A last rank of two can be used twice, not just once.
        self.assertEqual(envelope([[0, 1]])[0], 1)
        self.assertEqual(envelope([[1, 0], [1, 0]])[0], F(1, 2))
        self.assertEqual(envelope([[1, 0], [1, 0]], F(3, 2))[0], F(3, 4))
        self.assertEqual(envelope([[1, 0], [1, 0]], 2)[0], 1)

    def test_price_example(self):
        table = [[F(9, 100)] + [F(1, 200)] * 16] * 16
        self.assertEqual(envelope(table)[0], F(1, 100))
        self.assertEqual(envelope(table, 2)[0], F(15, 1000))
        self.assertEqual(envelope(table, 17)[0], F(9, 100))

    def test_invalid_inputs(self):
        for table, gamma in (([], 1), ([[0.0]], 1), ([[0, 1], [0]], 1), ([[0]], 2), ([[2]], 1)):
            with self.assertRaises(ValueError):
                envelope(table, gamma)
