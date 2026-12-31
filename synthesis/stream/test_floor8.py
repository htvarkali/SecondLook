import tempfile
import unittest
import numpy as np
from engine8 import prepare
from test_engine8 import reference
import floor8


def direct_minimum(sizes,dense,increment):
    total = 0
    for i in range(max(sizes)):
        visits = [j for j,n in enumerate(sizes) if n>i]
        total += dense + sum(min(dense,(b-a)*increment) for a,b in zip(visits,visits[1:]))
    return total


class Demand(unittest.TestCase):
    def test_score_and_price(self):
        r = np.random.default_rng(815)
        x = r.integers(-7,8,(384,88))
        y = r.integers(4,size=len(x),dtype=np.int32)
        data = prepare((x,y,x[:157],y[:157]),8,40)
        # Here every interval costs 8*(88+128) before the rebuild cap.
        truth = reference(data)
        returns = 0
        with tempfile.TemporaryDirectory() as folder:
            engine = floor8.build(folder)
            for stride in (1,4):
                for rank in (0,16):
                    for goal in range(38,130,5):
                        stats,_,scores = engine.trial(data,goal,(13,floor8.ON_DEMAND,rank),
                                                      stride,trace=True)
                        mask = np.isfinite(scores)
                        np.testing.assert_array_equal(scores[mask],truth[mask])
                        self.assertEqual(stats['pairs'],stats['propagated'])
                        sizes = mask[stride-1::stride,:,0].sum(1).tolist()
                        self.assertEqual(sum(sizes),stats['seen'])
                        floor = direct_minimum(sizes,88*128,8*stride*(88+128))
                        paid = stats['dense']*88*128 + stats['pairs']*(88+128)
                        self.assertEqual(floor,paid)
                        returns += int(stats['pairs']>8*stride*(stats['seen']-stats['dense']))
        self.assertGreater(returns,0)

    def test_original_engine(self):
        self.assertEqual(floor8.source().count('else if (demand)'),1)
        self.assertNotIn('else if (demand)',(floor8.s.HERE/'net.cpp').read_text())
