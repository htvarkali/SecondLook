import tempfile
import unittest
from unittest.mock import patch
import numpy as np

import choice9 as m
import transfer9 as t


class Choice(unittest.TestCase):
    def test_endpoint_certificate(self):
        menu = {a: [[200, 210]] for a in m.CONTROLS}
        menu['Tuned'] = [[100, 190], [120, 120], [109, 131]]
        decision = m.choose(menu)
        self.assertEqual(decision['index'], 2)
        self.assertTrue(decision['forecast'])
        for x in np.linspace(0, 1, 97):
            prices = [(1-x)*a+x*b for a,b in menu['Tuned']]
            self.assertLessEqual(prices[2]/min(prices), decision['within']+1e-12)

    def test_boundary(self):
        menu = {a: [[100, 200]] for a in m.CONTROLS}
        menu['Tuned'] = [[95, 190]]*2
        self.assertTrue(m.choose(menu)['forecast'])
        self.assertEqual(m.choose(menu)['index'], 0)
        menu['Dual'] = [[99, 500]]
        self.assertFalse(m.choose(menu)['forecast'])

    def test_clock_independence(self):
        grid = m.options(1)
        row = dict(hit=8, cost={a: [[2+i, 3+i] for i in range(len(g))]
                                for a,g in grid.items()},
                   ns={a: list(range(1, len(g)+1)) for a,g in grid.items()})
        first = m.select([row], 1)
        for times in row['ns'].values():
            times.reverse()
        second = m.select([row], 1)
        self.assertNotEqual(first['policies']['Tuned'], second['policies']['Tuned'])
        self.assertEqual(first['model'], second['model'])
        self.assertEqual(first['policies']['Price'], second['policies']['Price'])

    def test_paired_synthetic(self):
        r = np.random.default_rng(41)
        x = r.integers(-7, 8, (1550, 48))
        y = r.integers(3, size=len(x), dtype=np.int32)
        panel = (x, y, x[:147], y[:147])
        with tempfile.TemporaryDirectory() as temp, patch.object(m, 'DEV', range(31, 36)), \
                patch.object(m, 'TEST', [43]), patch.object(m, 'TASKS', ['usps']):
            engine = t.floor8.build(temp)
            spec = t.pilot(engine, panel)
            target = (*panel[:2], np.resize(x, (2007, 48)), np.resize(y, 2007))
            results = t.run(engine, target, spec)
            m.verify({'usps': results}, {'usps': spec})
            results['rows'][0]['runs']['Delay']['correct'] = -1
            with self.assertRaises(RuntimeError):
                m.verify({'usps': results}, {'usps': spec})


if __name__ == '__main__':
    unittest.main()
