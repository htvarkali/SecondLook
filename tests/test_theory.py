"""Independent finite checks of the restart-price example and Hessian inertia."""
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gen import Net
from plateau_check import OUTPUT, checks, inertia
sys.path.pop(0)


def best_ratio(price, purchase, cutoff=900):
    """Exhaust the three equiprobable starts in the break-even example.

    Before measuring, only the future success bit is known. A purchased
    diagnostic distinguishes the two successes, allowing different actions.
    Include all choices of continuing/stopping, even dominated ones.
    """
    best = float("inf")
    for buy_failure, buy_success in product((False, True), repeat=2):
        if purchase == "never" and (buy_failure or buy_success):
            continue
        if purchase == "always" and not (buy_failure and buy_success):
            continue
        for fast, slow, failed in product((False, True), repeat=3):
            if not buy_success and fast != slow:
                continue
            hits = fast + slow * (cutoff >= 800)
            if not hits:
                continue
            total = 300 + 100 * fast + (min(cutoff, 800) - 100) * slow + (cutoff - 100) * failed
            total += price * (buy_failure + 2 * buy_success)
            best = min(best, Fraction(total, hits))
    return best


class RestartPriceTests(unittest.TestCase):
    def test_perfect_success_warning_and_mandatory_price(self):
        self.assertEqual(best_ratio(0, "never"), 550)
        # Compare optimized ratios at, below and above the exact price.
        for price in (0, 49, 50, 51, 100):
            self.assertEqual(best_ratio(price, "always") < 550, price < 50)
        self.assertEqual(best_ratio(50, "always"), 550)
        self.assertEqual(best_ratio(0, "always"), 400)

    def test_cutoff_selection_changes_price(self):
        def best_on_grid(price, purchase):
            return min(best_ratio(price, purchase, cutoff) for cutoff in (200, 900))

        threshold = Fraction(100, 3)
        self.assertEqual(best_on_grid(0, "never"), 500)
        self.assertLess(best_on_grid(threshold - 1, "always"), 500)
        self.assertEqual(best_on_grid(threshold, "always"), 500)
        self.assertGreater(best_on_grid(threshold + 1, "always"), 500)
        # Optimizing the cheap rule can reverse a comparison at a fixed cutoff.
        self.assertLess(best_ratio(40, "always"), best_ratio(0, "never"))
        self.assertGreater(best_on_grid(40, "always"), best_on_grid(0, "never"))

    def test_optional_purchase(self):
        # Given success, U is 450 or -150. The conditional gap is 75.
        # Given failure, U is always -800, so the gap is zero.
        self.assertEqual(best_ratio(60, "optional"), 520)
        self.assertGreater(best_ratio(60, "always"), 550)
        self.assertEqual(best_ratio(75, "optional"), 550)
        self.assertEqual(best_ratio(76, "optional"), 550)


class HessianTests(unittest.TestCase):
    def test_block_formula_with_arbitrary_labels(self):
        rng = np.random.default_rng(312)
        for d in (1, 2, 3, 4):
            m = 3
            net = Net(d, m)
            params = rng.uniform(-1, 1, (1, net.p))
            params[:, -m-1:] = 0
            hidden_end = m * (d + 1)
            hidden = params[0, :hidden_end].reshape(m, d + 1)
            hidden_values = 1 / (1 + np.exp(-net.Xt @ hidden.T))
            output_features = np.column_stack((hidden_values, np.ones(net.n)))
            for labels in (np.zeros(net.n), np.ones(net.n), net.Y):
                with self.subTest(d=d, labels=labels.tolist()):
                    net.Y = labels
                    expected = np.zeros((net.p, net.p))
                    expected[hidden_end:, hidden_end:] = (
                        output_features.T @ output_features / (8 * net.n)
                    )
                    for j in range(m):
                        values = hidden_values[:, j]
                        coeff = (0.5 - labels) * values * (1 - values)
                        c = coeff @ net.Xt / (2 * net.n)
                        block = slice(j * (d + 1), (j + 1) * (d + 1))
                        expected[block, hidden_end + j] = c
                        expected[hidden_end + j, block] = c
                    hessian = net.hess(params)[0]
                    np.testing.assert_allclose(hessian, expected, rtol=0, atol=1e-15)
                    np.testing.assert_array_equal(
                        inertia(np.linalg.eigvalsh(hessian)), [m, m * d, m + 1]
                    )

    def test_degenerate_hidden_units(self):
        # Constant hidden units have zero mixed columns for XOR.
        net = Net(2, 2)
        params = np.zeros((2, net.p))
        params[1, :2] = np.log(3)
        eig = np.linalg.eigvalsh(net.hess(params))
        np.testing.assert_array_equal(inertia(eig)[:, 0], [0, 1])

    def test_archived_counts(self):
        with OUTPUT.open(encoding="utf-8", newline="") as stream:
            archived = list(csv.DictReader(stream))
        generated = checks()
        self.assertEqual([{k: str(v) for k, v in row.items()} for row in generated], archived)
        self.assertEqual(sum(row["full_inertia_matches"] for row in generated), 2500)
        self.assertEqual(generated[0]["pilot_step100_with_m_negative"], 47)


if __name__ == "__main__":
    unittest.main()
