import itertools
import unittest

import account8


class RowPrices(unittest.TestCase):
    def test_direct_scan(self):
        for visits in itertools.product(range(4),repeat=5):
            for f,s in [(3,8),(8,3),(9,3),(1,1),(23,4)]:
                expected = 0
                for row in range(3):
                    dates = [j for j,m in enumerate(visits) if m>row]
                    if dates:
                        expected += f+sum(min(f,(b-a)*s) for a,b in zip(dates,dates[1:]))
                self.assertEqual(expected,account8.floor_price(visits,f,s))

    def test_reject_fractional_tile(self):
        with self.assertRaises(ValueError):
            account8.trace([3,5,6],10,32,6,1,(3,8,0),False)

    def test_reconstruction(self):
        root = account8.study.HERE
        self.assertEqual(account8.tables(root/'demand8.json'),(root/'ACCOUNT.md').read_text())
