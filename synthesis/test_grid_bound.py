"""Verify outward rounding and the rejection of an understated witness."""

import unittest
from fractions import Fraction as Q
from grid_bound import coefficients, N, SCALE, valid


class TestCertificate(unittest.TestCase):
    def test_outward(self):
        grid = (512, 1024, 2048)
        prob = (Q(2, 7), Q(3, 7), Q(4, 7))
        values = {n: [int(p * SCALE)] for n, p in zip(grid, prob, strict=True)}
        A, b = coefficients(values, grid, 1)
        self.assertTrue(
            all(w <= SCALE * p * (N - n) for w, p, n in zip(A[0], prob, grid, strict=True))
        )
        self.assertGreaterEqual(
            b[0],
            SCALE * sum((v - u) * p for u, v, p in zip(grid, grid[1:] + (N,), prob, strict=True)),
        )
        self.assertFalse(valid(A, b, [0] * 3))
        self.assertTrue(valid(A, b, [SCALE] * 3))

    def test_boundary(self):
        self.assertTrue(valid([[1, 2], [7, 1]], [3, 8], [SCALE, SCALE]))
        self.assertFalse(valid([[1, 2], [7, 1]], [3, 8], [SCALE, SCALE - 1]))
