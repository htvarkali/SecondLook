import copy
import json
import unittest

import result8
import study8


class TestStress(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = json.loads((study8.HERE/'stress.json').read_bytes())

    def test_same_price_and_calls(self):
        summary = list(result8.rows_of(self.results))
        self.assertEqual(len(summary),6)
        for row in summary:
            self.assertGreaterEqual(row['work'],0)
            self.assertEqual(row['best'],min(result8.CONTROLS,key=row['totals'].get))
        self.assertEqual(result8.tables(self.results),(study8.HERE/'STRESS.md').read_text())

    def test_reject_extra_products(self):
        sample = copy.deepcopy(self.results)
        sample['isolet']['rows'][1]['runs']['Demand']['pairs'] += 1
        with self.assertRaises(AssertionError):
            result8.check(sample)
