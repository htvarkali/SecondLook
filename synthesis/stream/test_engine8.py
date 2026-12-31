import tempfile
import unittest
import numpy as np
from engine8 import B, Engine, prepare


def away(x):
    return np.copysign(np.floor(np.abs(x)+.5), x)


def reference(data):
    train, ty, panel, _, w0, v0 = data
    w, v = w0/2**20, v0/2**18
    relu = lambda t: np.rint(t.clip(0,8)*2**14)/2**14
    out = []
    for i in range(0,len(train),B):
        x = train[i:i+B]/64
        z = x@w
        a = relu(z)
        f = a@v
        exp = np.exp(f - f.max(axis=1,keepdims=True))
        e = exp/exp.sum(axis=1,keepdims=True)
        e[np.arange(B),ty[i:i+B]] -= 1
        delta = -(e@v.T)*((z>0)&(z<8))/B
        w += (64*x).T@away(delta*2**14).clip(-2**20,2**20)/2**20
        v = away((v - (a.T@e)/(B*16))*2**18).clip(-2**21,2**21)/2**18
        out.append(relu((panel/64)@w)@v * 2**32)
    return np.array(out)


class TestNet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.engine = Engine(cls.temp.name)
        r = np.random.default_rng(4321)
        x = r.integers(-7,8,size=(385,88))
        y = r.integers(4,size=len(x),dtype=np.int32)
        cls.data = prepare((x,y,x[:69],y[:69]),17,37)
        cls.ref = reference(cls.data)
        cls.counts = (cls.ref.argmax(axis=2)==y[:69]).sum(axis=1)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_all_logits(self):
        for stride in [1,4]:
            for cfg in [(0,0,0),(0,stride,0),(0,16,0),(11,7,4),(13,16,8)]:
                rec,counts,values = self.engine.trial(self.data,1,cfg,stride,trace=True)
                self.assertEqual(rec['hit'],stride)
                np.testing.assert_array_equal(values[stride-1],self.ref[stride-1])
                rec,counts,values = self.engine.trial(self.data,70,cfg,stride,trace=True)
                idx = slice(stride-1,None,stride)
                mask = np.isfinite(values)
                np.testing.assert_array_equal(values[mask],self.ref[mask])
                if cfg[0]==0:
                    np.testing.assert_array_equal(values[idx],self.ref[idx])
                    np.testing.assert_array_equal(counts[idx],self.counts[idx])

    def test_early_stop_and_reentry(self):
        gaps = False
        for goal in range(12,51,2):
            for stride, start in [(1,1),(4,1),(1,10)]:
                check = np.arange(1,len(self.counts)+1)
                hits = check[(check%stride==0)&(check>=start)&(self.counts>=goal)]
                hit = int(hits[0]) if hits.size else 0
                for cfg in [(6,8,4),(9,16,0),(3,0,8),(0,32,0)]:
                    rec,counts,values = self.engine.trial(self.data,goal,cfg,stride,start,True)
                    self.assertEqual(rec['hit'],hit)
                    self.assertEqual(rec['correct'],int(self.counts[hit-1]) if hit else 0)
                    mask = np.isfinite(values)
                    self.assertEqual(mask.sum(),rec['seen']*4)
                    np.testing.assert_array_equal(values[mask],self.ref[mask])
                    gaps |= rec['propagated']>(rec['seen']-rec['dense'])*B*stride
        self.assertTrue(gaps)

    def test_invalid_input(self):
        bad = list(self.data)
        bad[0] = bad[0]+.5
        with self.assertRaises(ValueError):
            self.engine.trial(bad, 10, (6,8,0))
        with self.assertRaises(ValueError):
            self.engine.trial(self.data, 10, (6,8,1), 4)
