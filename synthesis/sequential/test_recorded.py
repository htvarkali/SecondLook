import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np
import recorded as r
import study7 as s
from test_study7 import reference


class Archive(unittest.TestCase):
    def test_balanced(self):
        seq=list(r.orders())
        for i in range(0,24,6):
            for pos in zip(*seq[i:i+6]):
                self.assertCountEqual(pos,r.POLICY)
            self.assertCountEqual([(a,b) for row in seq[i:i+6] for a,b in zip(row,row[1:])],
                                  itertools.permutations(r.POLICY,2))

    def test_order_and_counts(self):
        rng=np.random.default_rng(265)
        c=6
        y=np.repeat(np.arange(12)%c,[31,4,3,7,8,2,39,10,5,1,2,22])
        x=rng.normal(size=(len(y),561)).astype(np.float32)
        v=rng.normal(size=(c*200,561)).astype(np.float32)
        z=np.repeat(np.arange(c),200)
        _,a,b,ev,options=r.layout('har',(x,y),(v,z))
        np.testing.assert_array_equal(a[ev],x)
        ids=r.schedule(20,ev,options)
        self.assertCountEqual(ev,ids)
        self.assertEqual(list(ids[c:]),[j for j in ev if j not in ids[:c]])
        self.assertGreater(len(a)//c,64)
        a,b=a[:,:12].copy(),b.reshape(c,200,561)[:,:9,:12].reshape(c*9,12).copy()
        truth=reference(a,b,c,ids)
        self.addCleanup(setattr,s,'_lib',s._lib)
        with tempfile.TemporaryDirectory() as temp:
            r.build(Path(temp))
            for mode,width in r.POLICY.values():
                row,trace=s.run(a,b,c,ids,9,1,mode,width,32)
                s.check(row,trace,truth,1)
