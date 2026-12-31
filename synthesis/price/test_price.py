"""`python -B -m unittest test_price` (run from this folder)."""
import contextlib
import io
import unittest
from fractions import Fraction as F
from math import comb

import numpy as np

import archive
import price
import random_checks


class Prices(unittest.TestCase):
    def test_closed_form_is_the_maximum(self):
        for a in (0.5, 0.05, 0.01, 1e-4):
            for b in (1.0, 0.5 + a / 2, 3 * a):
                b = min(b, 1.0)
                S = np.geomspace(a, b, 200001)
                numeric = ((1 + np.log(S / a)) / (1 + S - a)).max()
                self.assertAlmostEqual(price.U(a, b), numeric, places=7)

    def test_U_d_increases_to_U(self):
        values = [price.U_d(0.01, 1, d) for d in (2, 3, 5, 20, 200, 20000)]
        self.assertTrue(all(x < y for x, y in zip(values, values[1:])))
        self.assertLess(values[-1], price.U(0.01))
        self.assertAlmostEqual(values[-1], price.U(0.01), places=3)

    def test_label_example_attains_U_d_exactly(self):
        a, b = F(1, 100), F(4, 100)                 # b below the maximiser, so S* = b
        risk, critical = price.label_example(a, b, [a / b * q for q in (1, 2, 4)])
        self.assertEqual(risk, a / b)
        self.assertEqual(critical, (1 + 2 * F(1, 2)) / (1 + b - a))
        self.assertAlmostEqual(float(critical), price.U_d(0.01, 0.04, 3), places=12)

    def test_V3_against_brute_force(self):
        a = 0.01
        x = np.geomspace(a, 1, 1500)
        x2, x3 = x[:, None], x[None, :]
        for rho in (0.1, 0.5, 0.75):
            two = 1 - a / x - rho * (1 - a)
            three = np.where(x3 >= x2, two[:, None] + 1 - x2 / x3 - rho * (1 - x2), -np.inf)
            brute = 1 - rho + max(0, two.max(), three.max())
            self.assertAlmostEqual(price.committed_value(rho, a, d=3), brute, places=4)
        self.assertAlmostEqual(price.committed_value(0.75, a, d=3), 0.6575, places=5)

    def test_n16_and_proposition_7(self):
        ex = price.n16_example()
        self.assertEqual(ex["single"], [1, 1, 1])
        self.assertEqual(ex["committed", False], 1)
        self.assertEqual(ex["adaptive", False], F(2585000, 1508053))
        self.assertEqual(ex["committed", True], F(84, 43))
        self.assertEqual(ex["adaptive", True], F(6687500, 3370641))
        for T, digits, ratio in ((4, 6, 1.739029), (8, 14, 1.869639)):
            computed, certified = price.family_two_looks(T, digits)
            self.assertAlmostEqual(float(computed), ratio, places=5)
            self.assertLessEqual(certified, computed)
            self.assertAlmostEqual(float(certified), ratio, delta=0.002)

    def test_G_curve_against_large_panel(self):
        N, T, D, alpha = 10**6, 5 * 10**5, 2.0, 0.01
        k = round(T - D * np.sqrt(T * (1 - T / N)))
        G, best = price.G_curve(D, alpha)
        values = []
        for unseen in np.linspace(best - 0.15, best + 0.15, 31):
            n = round((1 - unseen) * N)
            mean, sd = n * T / N, np.sqrt(n * (T / N) * (1 - T / N))
            x = np.arange(int(mean - 9 * sd), int(mean + 9 * sd))
            power = price.lower_tail_power(price.hypergeom(N, T, n, x),
                                           price.hypergeom(N, k, n, x), alpha)
            values.append((1 - n / N) * power)
        self.assertAlmostEqual(max(values), G, delta=0.001)

    def test_normal_limit_peak(self):
        fixed, coin, G = price.adaptive_factor(0.36, 0.01)
        self.assertAlmostEqual(fixed, 1.0, delta=0.001)
        self.assertAlmostEqual(coin, 1.2715, delta=0.001)
        self.assertAlmostEqual(G, 0.012802, places=5)


class Certificate(unittest.TestCase):
    def test_upper_bound_and_tight_on_a_tiny_panel(self):
        """N=8, T=6, against the linear program over all policies on the 256 orders."""
        N, T, looks, alpha = 8, 6, (2, 4, 6), 0.05
        counts = [3, 4, 5, 5, 7, 8]
        failing = [3, 4, 5]
        words = (np.arange(2**N)[:, None] >> np.arange(N - 1, -1, -1)) & 1
        states = [T] + counts
        P = np.array([(words.sum(1) == K) / comb(N, K) for K in states])
        views = [np.arange(2**N) >> (N - n) for n in looks]
        prior = np.r_[0, np.full(len(counts), 1 / len(counts))]
        right = np.array([[K in failing] for K in states])
        g = {n: 1 - n / N for n in looks}
        screens = archive.Screens(N, T, counts, looks, alpha)

        def brute(coin, cap_above):
            caps = np.array([alpha] + [1.0 if K < T else cap_above for K in counts])
            q = random_checks.Problem(prior, P, views, right, caps)
            q.g = np.array([g[n] for n in looks])
            single = max(q.g * [q.single(i) for i in range(len(looks))])
            return random_checks.critical(q, "jump", coin), single

        for tied in (False, True):
            if tied:
                q = random_checks.Problem(prior, P, views, right,
                                          np.array([alpha] + [1.0] * len(counts)))
                power = [q.single(i) for i in range(3)]
                g = dict(zip(looks, np.minimum.accumulate(1 / np.array(power))))
            for coin in (False, True):
                exact, floor = brute(coin, 1.0)         # cap at T only: the same relaxation
                upper = screens.critical_price(g, floor, coin)
                self.assertGreaterEqual(upper, exact - 1e-7 * floor)
                self.assertLessEqual(upper, exact + 3e-4 * floor)
                self.assertLessEqual(brute(coin, alpha)[0], upper + 1e-7 * floor)


class RandomProblems(unittest.TestCase):
    def test_one_seed_and_the_coin_example(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(random_checks.main(["3", "--seconds", "6"]), 0)
        fixed, coin = random_checks.coin_example()
        self.assertAlmostEqual(fixed, 1.0, places=6)
        self.assertAlmostEqual(coin, 1909 / 1009, places=5)


if __name__ == "__main__":
    unittest.main()
