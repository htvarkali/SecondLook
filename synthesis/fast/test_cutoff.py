"""Synthetic checks only. Run as a script with --benchmark for timing."""

from math import comb
import os
from pathlib import Path
from random import Random
from statistics import median
import sys
from time import perf_counter_ns
import unittest
from unittest.mock import patch

import cutoff


def exact_spends(M, n, k):
    """Direct counting, independent of both recurrences.

    For each x return the smallest integer risk that permits rejection at x.
    """
    den = comb(M, n)
    counts = [comb(k, x) * comb(M - k, n - x) for x in range(n + 1)]
    return [(1000 * sum(counts[x:]) + den - 1) // den for x in range(n + 2)]


class CutoffTests(unittest.TestCase):
    def test_exhaustive(self):
        for M in range(13):
            for n in range(M + 1):
                spends = [exact_spends(M, n, min(k, M)) for k in range(M + 3)]
                for p in range(1001):
                    expected = tuple(next(x for x, q in enumerate(row) if q <= p)
                                     for row in spends)
                    args = M, n, M + 2, p
                    self.assertEqual(cutoff.cutoffs(*args), expected, args)

    def test_reference(self):
        rng = Random(83034)
        for _ in range(100):
            M = rng.randrange(1, 16385)
            args = M, rng.randrange(M + 1), rng.randrange(2049), rng.randrange(1, 1000)
            self.assertEqual(cutoff.cutoffs(*args), cutoff._reference(*args), args)
        for M in (2**31 - 1, 2**31, 2**40):
            args = M, M // 3, 20, 9
            self.assertEqual(cutoff.cutoffs(*args), cutoff._reference(*args), args)

    def test_invalid_parameters(self):
        for args in ((-1, 0, 1, 1), (3, -1, 1, 1), (3, 4, 1, 1),
                     (3, 2, -1, 0), (3, 2, 0, -1), (3, 2, 5, 1001)):
            with self.assertRaises(ValueError):
                cutoff.cutoffs(*args)
        with self.assertRaises(TypeError):
            cutoff.cutoffs(10, 3, 3, 1.0)

    def test_absent_kernel(self):
        missing = str(Path(__file__).resolve().with_name("absent-cutoff.shared"))
        for path in ("", "relative.so", missing):
            with patch.dict(os.environ, SECONDLOOK_CUTOFF_LIB=path):
                self.assertIsNone(cutoff._load_kernel())
        args = 91, 17, 70, 8
        with patch.object(cutoff, "_kernel", None):
            self.assertEqual(cutoff.cutoffs(*args), cutoff._reference(*args))

    @unittest.skipUnless(cutoff.native_available(), "Native kernel not configured")
    def test_native_and_ambiguous_tie(self):
        # For k=3 the probability of at least two errors is exactly 1/2.
        # Rounding at k=2 leaves that equality unresolved by the interval.
        args = 10, 5, 10, 500
        with patch.object(cutoff, "_reference", wraps=cutoff._reference) as fallback:
            self.assertEqual(cutoff.cutoffs(*args), (1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6))
            fallback.assert_called_once_with(*args)
        for args in SYNTHETIC:
            expected = cutoff._reference(*args)
            with patch.object(cutoff, "_reference", side_effect=AssertionError("Unexpected fallback")):
                self.assertEqual(cutoff.cutoffs(*args), expected)


SYNTHETIC = ((12288, 4096, 2100, 3), (8192, 1024, 2200, 3), (9216, 3072, 2000, 5))


def benchmark():
    """Seven paired timings of one three-table batch, including Python conversion."""
    if not cutoff.native_available():
        raise SystemExit("Set SECONDLOOK_CUTOFF_LIB to the absolute compiled library path.")
    for args in SYNTHETIC:
        if cutoff.cutoffs(*args) != cutoff._reference(*args):
            raise AssertionError(args)
    funcs = (cutoff._reference, cutoff.cutoffs)
    samples = [[], []]
    for rep in range(7):
        for i in ((1, 0) if rep % 2 else (0, 1)):
            begin = perf_counter_ns()
            for args in SYNTHETIC:
                funcs[i](*args)
            samples[i].append((perf_counter_ns() - begin) / 1e6)
    original, fast = map(median, samples)
    print(f"Three tables, median of 7 batches: Python {original:.3f} ms, "
          f"native wrapper {fast:.3f} ms, ratio {original / fast:.2f}x")


if __name__ == "__main__":
    if sys.argv[1:] == ["--benchmark"]:
        benchmark()
    else:
        unittest.main()
