"""Exhaustive checks for the conditional row decision in EXPIRY.md."""
from fractions import Fraction
from itertools import combinations, permutations, product
from math import factorial, prod
import unittest


class FirstUnresolved(unittest.TestCase):
    def test_independent_completion(self):
        for n in (2,3):
            mask=set(range(n))
            labels=(0,1)
            for flat in product((0,1),repeat=2*n):
                scores=(flat[:n],flat[n:])
                for k in range(1,n+1):
                    for cols in map(set,combinations(range(n),k)):
                        choices=[]
                        for row,y in zip(scores,labels):
                            rivals={j for j in mask if (row[j],-j)>(row[y],-y)}
                            choices.append((0,1) if y in cols or rivals<=cols else (0,))
                        observed=set()
                        for pairs in product((-1,2),repeat=2*k):
                            outcome=[]
                            for i,(row,y) in enumerate(zip(scores,labels)):
                                vals=list(row)
                                for j,z in zip(sorted(cols),pairs[i*k:i*k+k],strict=True):
                                    vals[j]=z
                                outcome.append(int(vals.index(max(vals))==y))
                            observed.add(tuple(outcome))
                        self.assertEqual(observed,set(product(*choices)))

    def test_threshold(self):
        for prices in ((2,), (1,4), (2,1,5), (2,3,6,7), (1,1,1,21,21)):
            n=len(prices)
            def weight(group):
                return prod(prices[j] for j in group)
            def elem(j):
                return sum(map(weight,combinations(range(n),j)))
            for t in range(1,n+1):
                k=n-t+1
                m=max(t,k)
                value=sum(prices)-Fraction(elem(m+1),elem(m))
                worst=Fraction(0)
                for bits in product((0,1),repeat=n):
                    bill=0
                    for order in permutations(range(n)):
                        cost=hits=0
                        for count,i in enumerate(order,1):
                            cost+=prices[i]
                            hits+=bits[i]
                            if hits>=t or count-hits>=k:
                                break
                        # Uniform order inside the initial m-subset and in its complement.
                        bill+=cost*weight(order[:m])
                    expected=Fraction(bill,elem(m)*factorial(m)*factorial(n-m))
                    worst=max(worst,expected)
                    if sum(bits)==t and t==m or n-sum(bits)==k and k==m:
                        self.assertEqual(expected,value)
                self.assertEqual(worst,value)
