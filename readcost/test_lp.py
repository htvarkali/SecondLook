"""Synthetic checks of frontier certificates against an independent forward LP."""

from fractions import Fraction
from itertools import combinations
from math import comb
from unittest import TestCase

import frontier
from lp_reference import solve, transition


def enumerate_policy(size, target, grid, counts, fee, penalty, cert):
    """Directly inspect every binary ordering, counting reads as they occur."""
    p = Fraction(cert["other_ticks"], cert["ticks"])
    risks = [Fraction(0)] * (size + 1)
    total = Fraction(0)
    for k in range(size + 1):
        for ones in combinations(range(size), k):
            for name, weight in [("safe", 1 - p), ("other", p)]:
                prob = weight / comb(size, k)
                i = x = reads = 0
                while True:
                    action = cert[name][i][x] if x < target else 0
                    if action == -1:
                        n = grid[i - 1]
                        if not i or (size + 1) * x > n * (target + 1):
                            raise ValueError("Invalid rejection")
                        risks[k] += prob
                        gain = size - n if k < target else -penalty
                        break
                    reads += 1
                    if action == 0:
                        gain = 0
                        break
                    if not i < action <= len(grid):
                        raise ValueError("Invalid destination")
                    i = action
                    x = sum(j < grid[i - 1] for j in ones)
                total += prob * counts.count(k) * (gain - fee * (reads - 1))
    return total / len(counts), risks[target:]


class LPTest(TestCase):
    def test_reference_flow(self):
        for n, m in [(0, 4), (1, 4), (3, 6), (4, 5)]:
            mass = [0.0] * (m + 1)
            for x in range(n + 1):
                for y, p in transition(n, x, m):
                    mass[y] += p / (n + 1)
            for v in mass:
                self.assertAlmostEqual(v, 1 / (m + 1))

    def test_synthetic_certificates(self):
        for args in [
            (8, 4, [2, 4, 6], [0, 1, 2, 3, 4, 5], 1, 8),
            (8, 3, [2, 4, 6], [0, 1, 2, 5, 8], 1, 8),  # no empirical mass at T
            (9, 4, [2, 5, 6, 8], [1, 2, 3, 6, 7], 0, 9),
            (7, 3, [1, 3, 6], [0, 4, 5], 2, 7),  # finish directly
            (6, 2, [1, 2, 5], [0, 1, 2, 2, 4], 1, 2),
            (8, 4, [1, 3, 5], [0, 1, 2, 4, 5, 7], 1, 8),
        ]:
            for limit in [Fraction(1, 100), Fraction(1, 5)]:
                with self.subTest(args=args, limit=limit):
                    cert = frontier.certify(*args, limit=limit)
                    exact, risks = enumerate_policy(*args, cert)
                    self.assertEqual(exact, cert["lower"])
                    self.assertEqual(risks[0], cert["risk"])
                    self.assertLessEqual(max(risks), limit)
                    self.assertEqual(risks, sorted(risks, reverse=True))
                    cap = solve(*args, limit, restricted=True)
                    cap_t = solve(*args, limit, restricted=True, target_only=True)
                    free = solve(*args, limit)
                    relaxed = solve(*args, limit, target_only=True)
                    self.assertAlmostEqual(cap["value"], cap_t["value"], places=8)
                    self.assertAlmostEqual(cap["value"], float(exact), places=8)
                    self.assertLessEqual(max(cap_t["risks"]), float(limit) + 1e-8)
                    self.assertLessEqual(max(free["risks"]), float(limit) + 1e-8)
                    self.assertLessEqual(cap["value"], free["value"] + 1e-8)
                    self.assertLessEqual(free["value"], relaxed["value"] + 1e-8)
                    self.assertLessEqual(relaxed["value"], float(cert["upper"]) + 1e-8)

    def test_near_tight(self):
        args = 8, 4, [2, 4, 6], [0, 1, 2, 3, 4, 5], 1, 8
        cert = frontier.certify(*args)
        self.assertEqual(cert["upper"], Fraction(177, 350))
        self.assertLess(cert["upper"] - cert["lower"], Fraction(1, 10**9))
        self.assertAlmostEqual(solve(*args)["value"], 177 / 350)

    def test_strict_cap_gap(self):
        # Let r be the probability of reading and a_i the probability of
        # reading AND rejecting given initial bit i. Then r>=a_0,a_1 and
        # 2a_0+a_1<=9/4 at T. The objective -r+(5a_0+a_1)/2 <= 13/8.
        # Equality at r=a_0=1, a_1=1/4 is feasible for every passing K.
        # The cap forces a_1=0, so its maximum is only 3/2.
        args = 6, 2, [1], [1, 2], 1, 1
        limit = Fraction(3, 4)
        cert = frontier.certify(*args, limit=limit)
        self.assertEqual(cert["lower"], Fraction(3, 2))
        self.assertEqual(cert["upper"], 2)
        self.assertAlmostEqual(solve(*args, limit, restricted=True)["value"], 1.5)
        free = solve(*args, limit)
        self.assertAlmostEqual(free["value"], 13 / 8)
        self.assertAlmostEqual(free["saved"], 35 / 16)
        self.assertAlmostEqual(free["extra_reads"], 3 / 16)
        self.assertAlmostEqual(free["misses"], 3 / 8)
        for k, risk in enumerate(free["risks"], start=2):
            self.assertAlmostEqual(risk, 1 - k / 8)

    def test_cap_and_counterexample(self):
        for size in range(3, 10):
            for t in range(1, size):
                for n in range(1, size):
                    for x in range(n + 1):
                        if (size + 1) * x <= n * (t + 1):
                            p = [
                                Fraction(comb(size - n, k - x), comb(size, k))
                                for k in range(t, size + 1)
                            ]
                            self.assertEqual(p, sorted(p, reverse=True))

        # CAP.md's policy rejects on 10 or on first bit 0 and at most
        # one success in the first 299. The latter is impossible for K>=3.
        def q(k):
            return Fraction(comb(298, k - 1), comb(300, k))

        self.assertLess(q(3), Fraction(1, 100))
        self.assertGreater(q(150), Fraction(1, 4))

    def test_bad_input(self):
        for grid, counts, fee, penalty in [
            ([2, 2], [1], 0, 1),
            ([2], [], 0, 1),
            ([1], [7], 0, 1),
            ([2], [2], 2, 1),
        ]:
            with self.assertRaises(ValueError):
                solve(6, 3, grid, counts, fee, penalty)
