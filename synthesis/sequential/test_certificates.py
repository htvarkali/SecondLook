import unittest
import numpy as np

from certificates import inspect_scores
from test_expiry import expiries


class Portable(unittest.TestCase):
    def test_small(self):
        rng=np.random.default_rng(73418)
        for _ in range(100):
            c,n=rng.integers(2,11,size=2).tolist()
            x=rng.integers(-2,3,size=(n,c))
            y=rng.integers(c,size=n)
            steps=[set(np.flatnonzero(rng.random(c)<.3)) for _ in range(6)]
            reach=sorted(expiries(x,y,steps,1))
            for target,when in enumerate(reach,1):
                cert=inspect_scores(x,y,target,iter(steps))
                self.assertEqual(cert.first_possible,when if when<=len(steps) else None)
                self.assertEqual(cert.correct,int((x.argmax(1)==y).sum()))
                for j in range(c):
                    changed=x.copy()
                    changed[:,j]=np.where(y==j,3,-3)
                    self.assertEqual(cert.run_upper[j],int((changed.argmax(1)==y).sum()))

    def test_anchors(self):
        x=[[1,1],[1,1]]
        self.assertEqual(inspect_scores(x,[0,0],1).first_possible,0)
        self.assertIsNone(inspect_scores(x,[1,1],1).first_possible)
        self.assertEqual(inspect_scores(x,[0,1],2,[[],[1,1]]).first_possible,2)

    def test_reject_invalid(self):
        args=([1],1,[])
        for matrix in ([[1]],[[0,np.inf]],[[1,np.nan]],[[0,1j]],['ab']):
            with self.assertRaises(ValueError):
                inspect_scores(matrix,*args)
        for invalid in (([2],1,[]),([1.],1,[]),([0],0,[]),([0],1,[[2]]),([0],True,[])):
            with self.assertRaises(ValueError):
                inspect_scores([[0,1]],*invalid)
