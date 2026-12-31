import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np

import study7 as s


def normalize(x, quantize=False):
    x=x.copy()
    n=np.sqrt(np.sum(x.astype(float)**2,axis=1,keepdims=True))
    x*=((255 if quantize else 1)/np.where(n==0,1,n)).astype(np.float32)
    if quantize:
        return (np.sign(x)*np.floor(np.abs(x)+.5)).clip(-63,63).astype(np.int64)
    return x


def reference(x, v, c, ids):
    mean=np.zeros(x.shape[1],np.float32)
    for j in ids[:c]:
        mean+=x[j]/np.float32(c)
    z=normalize(x-mean)
    q=normalize(v-mean,True)
    w=z[ids[:c]].copy()
    y=np.repeat(np.arange(c),len(v)//c)
    def acc():
        return (np.argmax(q@normalize(w,True).T,axis=1)==y).sum()
    trace=[acc()]
    for j in ids[c:]:
        w[j//(len(x)//c)]+=z[j]
        trace.append(acc())
    return np.array(trace)


class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        s.build(Path(cls.temp.name)/'test.dylib')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_all(self):
        for seed in range(20):
            rng=np.random.default_rng(seed)
            c=2+seed%6
            x=rng.normal(size=(30*c,53)).astype(np.float32)
            v=rng.normal(size=(5*c,53)).astype(np.float32)
            if seed==0:
                x.fill(0)
            if seed%2:
                v[::3]=0
            e=s.schedule(c,30,seed,s.ORDERS[seed%2])
            self.assertEqual(len(set(e)),len(e))
            truth=reference(x,v,c,e)
            _,path=s.run(x,v,c,e,1,1,3,7,1)
            np.testing.assert_array_equal(path,truth)
            for first,mode,gain,cut in itertools.product((1,5),(0,1,2),(1,4),(1,9)):
                r,t=s.run(x,v,c,e,gain,first,mode,7,cut)
                s.check(r,t,truth,first)
                self.assertEqual(r['target'],min(len(v),truth[0]+gain))

    def test_order(self):
        rows=s.orders()
        k=len(s.RULES)
        for i in range(0,len(rows),k):
            square=rows[i:i+k]
            for pos in zip(*square):
                self.assertCountEqual(pos,s.RULES)
            self.assertCountEqual([(a,b) for seq in square for a,b in zip(seq,seq[1:])],
                                  itertools.permutations(s.RULES,2))

    def test_invalid(self):
        a=np.zeros((8,5),np.float32)
        with self.assertRaises(RuntimeError):
            s.run(a,a,2,np.array([0,6,-1],np.int32),1,1,0,16,1)

    def test_crossing(self):
        rise,hits=s.gains([np.array([3,2,8,10]),np.array([4,5,4,9])],10)
        self.assertEqual((rise,hits),(3,[2,3]))
