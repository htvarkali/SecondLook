"""Synthetic checks only. No training runs or evaluation files are used."""
import math
import unittest
from fractions import Fraction

import numpy as np

from fallback import summarize_fallback


def replay(first_hits, warn, t, ca, cb, h):
    """Small independent path simulator. Warn flags cannot suppress earlier hits."""
    a, sa, b, sb = [], [], [], []
    for hit, warning in zip(first_hits, warn):
        a.append(min(hit, ca))
        sa.append(hit <= ca)
        stop = t if warning else cb
        b.append(min(hit, stop) + (h if hit > t else 0))
        sb.append(hit <= stop)
    return a, sa, b, sb


def run(first_hits, warn, t=4, ca=12, cb=10, h=3, seed=18):
    return summarize_fallback(*replay(first_hits, warn, t, ca, cb, h), t, ca, cb, h, seed)


class FallbackTests(unittest.TestCase):
    def test_early_hits_and_distinct_inclusive_deadlines(self):
        # A sees the hits through 6. B also sees 10 but rejects the hit at 5.
        r = run([0, 4, 5, 6, 10, 11], [1, 1, 1, 0, 0, 0], ca=6, cb=10, h=2.5)
        self.assertEqual((r["timeout_hits"], r["diagnostic_hits"]), (4, 4))
        self.assertAlmostEqual(r["timeout_cost_per_solve"], 27 / 4)
        self.assertAlmostEqual(r["diagnostic_cost_per_solve"], 44 / 4)
        self.assertAlmostEqual(r["mix_hit_rate"], 4 / 6)
        self.assertAlmostEqual(r["mix_vs_timeout_ratio"], (27 + .12 * 44) / (27 * 1.12))

    def test_no_information_continue_every_time(self):
        r = run([0, 1, 4, 5, 9, 10, 11, math.inf], [0]*8, ca=10, cb=10, h=1)
        self.assertEqual(r["gamma"], 1.1)
        self.assertAlmostEqual(r["mix_cost_per_solve"], (49 + 5 * r["p_diagnostic"]) / 6)
        self.assertGreater(r["mix_vs_timeout_ratio"], 1)

    def test_early_hit_remainder_is_necessary(self):
        r = run([5], [0], ca=20, cb=6, h=7)
        self.assertGreater(5 + 7, r["gamma"] * 5)
        self.assertAlmostEqual(r["mix_cost_per_solve"], 5 + 7 * r["p_diagnostic"])
        self.assertLess(r["mix_vs_timeout_ratio"], 1.25)

    def test_always_warn_attains_first_term_and_recovers_solves(self):
        r = run([5]*5, [1]*5, ca=20, cb=6, h=7)
        self.assertEqual(r["diagnostic_hits"], 0)
        self.assertTrue(math.isnan(r["diagnostic_cost_per_solve"]))
        self.assertEqual(r["gamma"], 11/5)
        self.assertEqual(r["bound_applicable"], 1)
        self.assertAlmostEqual(r["mix_vs_timeout_ratio"], 1.25)
        self.assertAlmostEqual(r["mix_cost_per_solve"], 6.25)
        self.assertGreater(r["mc_hits"], 0)

    def test_adverse_rule_approaches_second_term(self):
        previous = 1
        for n in (2, 10, 100, 10000):
            r = run([5] + [math.inf]*(n-1), [1] + [0]*(n-1), ca=6, cb=18, h=2)
            expected = 1 + Fraction(3, 40) * Fraction(20*n - 14, 6*n - 1)
            self.assertAlmostEqual(r["mix_vs_timeout_ratio"], float(expected))
            self.assertGreater(r["mix_vs_timeout_ratio"], previous)
            self.assertLess(r["mix_vs_timeout_ratio"], 1.25)
            previous = r["mix_vs_timeout_ratio"]
        self.assertLess(1.25 - previous, 0.00002)

    def test_mixture_is_not_an_average_of_completed_run_costs(self):
        r = run([5, 6, 7, math.inf], [0, 0, 1, 1], ca=100, cb=100, h=2)
        self.assertLess(r["mix_vs_timeout_ratio"], 1)
        p = r["p_diagnostic"]
        self.assertAlmostEqual(r["mix_cost_per_solve"], ((1-p)*118 + p*27) / ((1-p)*3 + p*2))
        self.assertNotAlmostEqual(r["mix_cost_per_solve"], (1-p)*118/3 + p*27/2)

    def test_no_reference_hits_or_zero_reference_cost(self):
        neither = run([math.inf], [1])
        b_only = run([7], [0], ca=6)
        instant = run([0], [1])
        for r in (neither, b_only, instant):
            self.assertEqual(r["bound_applicable"], 0)
            for key in ("bound_ratio", "mix_vs_timeout_ratio", "mc_ratio"):
                self.assertTrue(math.isnan(r[key]))
        self.assertEqual(neither["mc_hits"], 0)
        for key in ("mix_cost_per_solve", "mc_cost_per_solve", "mc_se"):
            self.assertTrue(math.isnan(neither[key]))
        self.assertTrue(math.isfinite(b_only["mix_cost_per_solve"]))
        self.assertEqual(instant["mix_cost_per_solve"], 0)

    def test_monte_carlo_cost_and_se(self):
        # Always warn on all survivors. Each A attempt solves for 5, B spends 11.
        r = run([5], [1], ca=20, cb=6, h=7)
        n, p = r["mc_attempts"], r["p_diagnostic"]
        self.assertEqual(n, r["mc_hits"] + r["mc_diagnostic_attempts"])
        expected_se = 11 * math.sqrt(p / (n * (1-p)**3))
        self.assertAlmostEqual(r["mc_se"], expected_se)
        self.assertAlmostEqual(r["mc_ratio_se"], expected_se / 5)
        self.assertLess(abs(r["mc_ratio"] - 1.25), 6 * r["mc_ratio_se"])
        mixed = run([0, 3, 5, 9, math.inf], [1, 1, 0, 1, 0])
        self.assertEqual(mixed, run([0, 3, 5, 9, math.inf], [1, 1, 0, 1, 0]))
        self.assertLess(abs(mixed["mc_cost_per_solve"] - mixed["mix_cost_per_solve"]),
                        6 * mixed["mc_se"])

    def test_bound_on_every_hit_time_and_warning_in_small_grids(self):
        for t in (1, 3):
            for ca in (t+1, t+4):
                for cb in (t+1, t+3):
                    for h in (1, 1.5, 8):
                        hits = list(range(max(ca, cb)+2)) + [math.inf]
                        values = replay(hits*2, [0]*len(hits) + [1]*len(hits), t, ca, cb, h)
                        a, sa, b, sb = map(np.asarray, values)
                        gamma = max(Fraction(t+h)/(t+1), Fraction(cb+h)/ca)
                        for x, y, solved in zip(a, b, sb):
                            self.assertLessEqual(Fraction(float(y)),
                                                 gamma * int(x) + int(solved and x > 0))
                        r = summarize_fallback(a, sa, b, sb, t, ca, cb, h, 19)
                        self.assertLessEqual(r["mix_vs_timeout_ratio"], 1.25)

    def test_reject_incompatible_costs_or_pairs(self):
        valid = ([6], [1], [9], [1], 4, 12, 10, 3, 19)
        for i, bad in [(0, []), (1, [1, 1]), (1, [2]), (0, [math.nan]), (0, [13]),
                       (0, [4]), (0, [5]), (0, [6.5]), (1, [0]), (2, [6]), (2, [9.1]),
                       (3, [0]), (4, 0), (5, 4), (6, 4.5), (7, 0.5), (8, None)]:
            with self.subTest(index=i, value=bad), self.assertRaises(ValueError):
                summarize_fallback(*valid[:i], bad, *valid[i+1:])
        with self.assertRaises(ValueError):  # A hit cannot be a B miss at a later cutoff.
            summarize_fallback([6], [1], [13], [0], 4, 12, 10, 3, 19)


if __name__ == "__main__":
    unittest.main()
