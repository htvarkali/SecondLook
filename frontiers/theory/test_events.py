"""Independent checks of the finite alphabet, certificate, infeasibility and power."""
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
import unittest

import numpy as np

from diagnostics.inference.pilot import terms
from diagnostics.inference.validate import (
    MIXED, MIXED_LAWS, binomial_counts, oracle_ratio, TARGET,
)
from frontiers.theory.events import (
    ALPHABET, cover_check, critical, endpoint, optimize, single_event, thresholds, verify,
)
from frontiers.theory.validate import (
    HIT, LOW, MID, HIGH, mixed_rate, verify_impossibility,
)


class FrontierTest(unittest.TestCase):
    def test_scaled_endpoints(self):
        self.assertEqual(len(ALPHABET), 137)
        for v in (F(0), F(3, 10), F(41, 149), F(1)):
            d, rows = endpoint(v)
            expected = np.array(terms(ALPHABET, float(v), 4, .85)).T
            np.testing.assert_allclose(np.array(rows)/d, expected, atol=2e-16)

    def test_sharp_binary_and_tail(self):
        certs = single_event(HIT)
        cap = max(cert.bound for cert in certs)
        self.assertGreaterEqual(cap, F(54, 61))
        self.assertLess(cap-F(54, 61), F(1, 10**7))
        self.assertEqual(thresholds(iter(certs), 256)[HIT], 236)
        self.assertEqual(critical(256, F(54, 61)), 236)

    def test_bad_certificates_fail_closed(self):
        c = optimize(0, F(1, 2), HIT)
        self.assertTrue(verify(c))
        self.assertFalse(verify(replace(c, bound=c.bound-F(1, 999))))
        with self.assertRaises(ValueError):
            verify(replace(c, lam=-1))
        with self.assertRaises(ValueError):
            cover_check([c])
        with self.assertRaises(ValueError):
            cover_check([c, c])
        with self.assertRaises(ValueError):
            optimize(0, 1, {(85, 85, 1)})

    def test_binomial_cutoff_by_summation(self):
        for q in (F(0), F(1), F(1, 20), F(54, 61), F(2, 3)):
            for n in (1, 5, 30):
                counts = binomial_counts(n, (q.numerator, q.denominator-q.numerator))
                direct = next(k for k in range(n+2) if 20*sum(counts[k:]) <= sum(counts))
                self.assertEqual(critical(n, q), direct)

    def test_mixed_rate_by_ordered_paths(self):
        rules = {LOW: 2, MID: 3, HIGH: 2}
        for weights in MIXED_LAWS.values():
            total = F(0)
            for path in product(range(5), repeat=4):
                if all(sum(MIXED[i] in event for i in path) >= k for event, k in rules.items()):
                    total += F(int(np.prod([weights[i] for i in path])), 100**4)
            self.assertEqual(total, mixed_rate(4, weights, rules))

    def test_distinct_null_witnesses(self):
        families = list(verify_impossibility())
        self.assertEqual(len(families), 64)
        for name, mask, price, *probs in families:
            self.assertGreater(oracle_ratio(MIXED, MIXED_LAWS[name]), TARGET)
            self.assertLessEqual(sum(p > 0 for p in probs), 3)
            if name == "mixed_warn_some":
                self.assertEqual(price, 80)

    def test_three_interval_solution(self):
        certs = [optimize(0, F(27, 64), LOW), optimize(F(27, 64), F(39, 64), MID),
                 optimize(F(39, 64), 1, HIGH)]
        rules = thresholds(certs, 256)
        self.assertEqual(rules, {LOW: 219, MID: 250, HIGH: 166})
        self.assertGreater(mixed_rate(256, MIXED_LAWS["mixed_warn_all"], rules), F(99, 100))
        self.assertLess(mixed_rate(256, MIXED_LAWS["mixed_warn_some"], rules), F(1, 10**8))


if __name__ == "__main__":
    unittest.main()
