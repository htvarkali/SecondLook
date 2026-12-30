import unittest
from unittest.mock import patch

import numpy as np
from check_sync import _roster as independent_roster
from development import gated_risk
from run_sync import PARAMS, certify, evaluate, roster


class TestSync(unittest.TestCase):
    def test_order(self):
        self.assertEqual(
            list(roster()), [(t, s, a) for t, s, arms in independent_roster() for a in arms]
        )
        self.assertEqual(len(set(roster())), 432)

    def test_exact(self):
        info = certify()
        for task, p in PARAMS.items():
            prob = gated_risk(p[1], *p[3:])
            self.assertLess(prob * 100, 1)
            self.assertLess(float(prob), info[task]["ungated"])

    def test_gates(self):
        for p in PARAMS.values():
            first, upper, last = p[3:]
            for count, second, n, stages in [
                (first, 0, 2560, 1),
                (first + 1, last, 4096, 2),
                (upper, last + 1, 6000, 3),
                (upper + 1, 0, 6000, 2),
            ]:
                x = np.zeros(6000, dtype=np.uint8)
                x[:count] = 1
                x[2560 : 2560 + max(0, second - count)] = 1
                with patch("run_sync.score", side_effect=lambda net, panel, i, j: x[i:j]):
                    record = evaluate(None, (None, x), "pair", p)
                self.assertEqual(record["images"], n)
                self.assertEqual(len(record["stages"]), stages)
                self.assertEqual(record["count"], int(x[:n].sum()))
