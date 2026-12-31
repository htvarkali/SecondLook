import json
import unittest

import numpy as np

import assess9 as a


class Results(unittest.TestCase):
    def test_switching_control(self):
        ns = np.full((24, 8), 200)
        ns[:12, 0] = ns[12:, 1] = 100
        ns[:, -1] = 120
        weights = np.zeros((2, 24), dtype=int)
        weights[0, :12] = weights[1, 12:] = 2
        winner, gain, lower = a.compare(ns, weights)
        self.assertEqual(winner, 'Full')
        self.assertAlmostEqual(gain, .2)
        self.assertAlmostEqual(lower, -.2)

    def test_frozen_evidence(self):
        raw = json.loads((a.s.HERE/'transfer9.json').read_bytes())
        forecast = json.loads(a.t.LOCK.read_bytes())
        report = a.tables(raw, forecast)
        self.assertEqual(report, (a.s.HERE/'OUTCOMES9.md').read_text())
        raw['gas']['rows'][0]['runs']['Price']['correct'] = -1
        with self.assertRaises(RuntimeError):
            a.tables(raw, forecast)


if __name__ == '__main__':
    unittest.main()
