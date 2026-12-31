from fractions import Fraction as F
from itertools import product
import unittest

from fixed_order import prices


class FixedOrderTests(unittest.TestCase):
    def test_exact_attainment_and_witness(self):
        for n in range(2,8):
            paths=list(product((0,1),repeat=n))
            for e in range(n):
                times, gross, strict = [], F(0), F(0)
                alpha = F(1,100)
                each = [F(0) for _ in range(n-1)]
                for errors in paths:
                    t = next((j for j in range(1,n+1) if sum(errors[:j])>e),n+1)
                    times.append(t)
                    if sum(errors)<=e:
                        self.assertEqual(t,n+1)
                        continue
                    # A least favorable passing completion exists through t-1.
                    mimic = errors[:t-1]+(0,)*(n-t+1)
                    self.assertEqual(sum(mimic),e)
                    gross += (alpha*(n-1)+(1-alpha)*(n-t))/n
                    strict += F(n-t,n)
                    for j in range(1,n):
                        each[j-1] += F(n-j,n)*(1 if sum(errors[:j])>e else alpha)
                zero,free,best,index = prices(times,n,alpha)
                self.assertEqual(free,gross/len(paths))
                self.assertEqual(zero,strict/len(paths))
                self.assertEqual(best,max(each)/len(paths))
                self.assertEqual(index,each.index(max(each))+1)
                self.assertGreaterEqual(free,best)


if __name__ == "__main__":
    unittest.main()
