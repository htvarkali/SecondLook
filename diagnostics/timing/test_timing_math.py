from fractions import Fraction as F
from itertools import combinations, product
import unittest

from diagnostics.timing import TIMES, ceiling, delay_terms, optimum, residual


class TimingTest(unittest.TestCase):
    def test_deadline_and_early_edge_cases(self):
        self.assertIsNone(optimum([None, None],10,4))
        self.assertIsNone(ceiling([None],10,55))
        self.assertEqual(optimum([0,5,10],10,4),5)
        self.assertIsNone(ceiling([0,10],10,20))
        self.assertEqual(optimum([80,None],10,4),98)
        with self.assertRaises(ValueError):
            optimum([85],10,4)

    def test_exact_subset_enumeration(self):
        for seq in product([0,5,10,15,30,80,None], repeat=3):
            for t, fee in product([5,10,20],[0,4]):
                early = [x for x in seq if x is not None and x<=t]
                rest = [x for x in seq if x is not None and x>t]
                base = sum(early)+(len(seq)-len(early))*(t+fee)
                values = [F(base+sum(y-t for y in subset),len(early)+k)
                          for k in range(len(rest)+1) if len(early)+k
                          for subset in combinations(rest,k)]
                self.assertEqual(optimum(seq,t,fee), min(values,default=None))

    def test_interval_endpoints_and_decomposition(self):
        for y, r, h in product([*range(0,81,5),None],[0,F(173,10),70,400],[0,4,40]):
            values = [residual(y,t,h,r) for t in TIMES]
            self.assertEqual(min(values), min(values[0],values[-1]))
            for i in range(len(TIMES)-1):
                extra, saved = delay_terms([y],TIMES[i],TIMES[i+1],h,r)
                self.assertEqual(values[i+1]-values[i],extra-saved)

    def test_interior_common_time_can_win(self):
        hits = [10,10,None]
        self.assertEqual(min(TIMES, key=lambda t: optimum(hits,t,4)),10)
        self.assertEqual(ceiling(hits,10,F(17)),4)


if __name__ == "__main__":
    unittest.main()
