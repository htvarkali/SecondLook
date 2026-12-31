import unittest
from fractions import Fraction as F
from itertools import combinations
from math import comb

from price_limits import tail, power, bounds, interval, uniform_column, SCALE


class PriceChecks(unittest.TestCase):
    def test_tails(self):
        for M in range(2,9):
            for k in range(M+1):
                for n in range(1,M):
                    sample = [sum(j<n for j in s) for s in combinations(range(M),k)]
                    for x in range(1,n+2):
                        self.assertEqual(tail(M,n,k,x), (
                            sum(t>=x for t in sample),sample.count(x-1),comb(M,k)))

    def test_randomization(self):
        self.assertEqual(power(9,7,7,8,True), F(2,9)*F(36,100))
        self.assertEqual(power(9,7,7,8,False), F(0))
        self.assertEqual(interval(F(1,3)), [3333333333,3333333334])
        self.assertEqual(interval(F(1,4)), [2500000000,2500000000])

    def test_integer_sweep(self):
        for M in range(2,15):
            totals = list(range(M+1)) + [M-1,M]
            for n in range(1,M):
                for allowed in range(M):
                    expected = sum(int(SCALE*power(M,n,allowed,k,True)) for k in totals)
                    self.assertEqual(uniform_column(M,n,allowed,totals),expected)

    def test_relaxation(self):
        # Vertices dominate all feasible cumulative allocations on this grid.
        cap = [F(1,5),F(2,5),F(7,10)]
        g = [F(8,9),F(4,9),F(2,9)]
        best,ub = bounds(cap,g)
        self.assertGreaterEqual(ub,best)
        for i in range(3):
            for a in range(3):
                for b in range(a,5):
                    for c in range(b,8):
                        path = [F(a,10),F(b,10),F(c,10)]
                        if any(path[:i]):
                            continue
                        gross = sum(x*y for x,y in zip(g, [path[0],path[1]-path[0],path[2]-path[1]]))
                        self.assertLessEqual(gross/(1+path[2]-path[i]),ub)


if __name__ == "__main__":
    unittest.main()
