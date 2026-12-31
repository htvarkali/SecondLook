from fractions import Fraction as F
from itertools import product,permutations
import unittest
from unittest.mock import patch

import numpy as np
import bet


def rational(err, pred, allowed):
    total = allowed-sum(pred)
    paths = [F(1)]*len(bet.FRACTIONS)
    for k,(x,q) in enumerate(zip(err,pred)):
        mu = total/(len(err)-k)
        residual = x-q
        if -1 < mu < 1:
            paths = [w*(1+F(str(f))*(residual-mu)/(1+mu))
                     for w,f in zip(paths,bet.FRACTIONS)]
        yield sum(paths)/len(paths)
        total -= residual


class BettingTests(unittest.TestCase):
    def test_fixed_passing_patterns(self):
        cache = (F(0),F(1),F(1,2),F(0))
        for pattern in product((0,1), repeat=4):
            if sum(pattern)>2:
                continue
            mean = F(0)
            for indices in permutations(range(4)):
                y = [pattern[i] for i in indices]
                q = [cache[i] for i in indices]
                exact = list(rational(y,q,2))
                mean += exact[-1]/24
                np.testing.assert_allclose(bet.wealth(y,q,2,1.5,4),list(map(float,exact)),
                                           rtol=1e-13)
            self.assertLessEqual(mean,1)

    def test_degenerate_and_invalid(self):
        self.assertEqual(bet.wealth([0],[1],0,1,1)[0],1)
        self.assertGreater(bet.wealth([1],[1],0,1,1)[0],bet.THRESHOLD)
        with self.assertRaises(ValueError):
            bet.wealth([0],[1],0,0,1)

    def test_cost_and_forced_completion(self):
        bits = np.array([[1]*bet.N,[0]*bet.N],bool)
        prices = {n:float(n)+1 for n in range(bet.STEP,bet.N+1,bet.STEP)}
        with patch.object(bet,'_values',return_value=np.full(11,101.)):
            rule = bet.fit(bits,np.zeros(bet.N),bet.N,prices,2)
        self.assertEqual(rule['lengths'],[bet.STEP])
        self.assertEqual(rule['predicted_images'],(bet.STEP+bet.N)/2)
        self.assertEqual(rule['predicted_ns'],(bet.STEP+bet.N+3)/2)
