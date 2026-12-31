import unittest
from pathlib import Path
import itertools
import tempfile
import numpy as np
import study7 as s
import segments as m
from test_study7 import reference


class Segments(unittest.TestCase):
    def test_order(self):
        rows=list(m.orders())
        self.assertEqual(len(rows),len(m.SEEDS))
        for i in range(0,len(rows),6):
            for pos in zip(*rows[i:i+6]):
                self.assertCountEqual(pos,m.ARMS)
            self.assertCountEqual([(a,b) for seq in rows[i:i+6] for a,b in zip(seq,seq[1:])],
                                  itertools.permutations(m.ARMS,2))

    def test_exact(self):
        previous=s._lib
        self.addCleanup(setattr,s,'_lib',previous)
        with tempfile.TemporaryDirectory() as temp:
            m.build(Path(temp))
            jumped=set()
            resumed=set()
            for seed in range(12):
                rng=np.random.default_rng(seed)
                c=7+seed%4
                x=rng.normal(size=(30*c,27)).astype(np.float32)
                v=rng.normal(size=(6*c,27)).astype(np.float32)
                if seed==0:
                    x.fill(0)
                if seed%2:
                    v[::5]=0
                for stream in m.STREAMS:
                    ev=m.schedule(c,seed,stream)
                    self.assertCountEqual(ev,s.schedule(c,30,seed,'mixed'))
                    truth=reference(x,v,c,ev)
                    for mode,width,gain in itertools.product((0,1,2,4,5),(3,13),(1,8,len(v))):
                        row,trace=s.run(x,v,c,ev,gain,1,mode,width,9)
                        s.check(row,trace,truth,1)
                        if row['jumps']:
                            jumped.add(mode)
                            if row['views']>row['jumps'] and stream=='burst':
                                resumed.add(mode)
            self.assertTrue({4,5}<=jumped)
            self.assertTrue({4,5}<=resumed)
