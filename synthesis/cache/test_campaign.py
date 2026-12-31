import unittest
from unittest.mock import patch

import numpy as np
import torch

import campaign as c


class CampaignTests(unittest.TestCase):
    def test_balance(self):
        for t in c.TASKS:
            rows = np.array(list(c.rotation(t)))
            self.assertEqual(rows.shape,(16,8))
            for block in (rows[:8],rows[8:]):
                for pos in block.T:
                    self.assertEqual(sorted(pos),sorted(c.ARMS))
        ids = [c.slot(t,b)+j for t in c.TASKS for b in range(16) for j in range(8)]
        self.assertEqual(len(set(ids)),256)

    def test_layout(self):
        rank = np.arange(c.N)[::-1]
        ids = c.order(71,rank,300)
        np.testing.assert_array_equal(ids[:300],rank[:300])
        perm = c.order(71,None,0)
        np.testing.assert_array_equal(ids[300:],perm[perm<c.N-300])
        z = np.zeros((c.N,10),np.float32)
        z[:,0] = np.arange(c.N)-200
        scores = c.extract([z[:100],z[100:]],torch.zeros(c.N,dtype=torch.long),ids)
        np.testing.assert_array_equal(scores[ids],z[:,0])
        np.testing.assert_array_equal(c.ranking([scores,2*scores]),ids)

    def test_union_transfer(self):
        spec = dict(census=1023,lengths=[1024,3072,11264],spends=[3,3,4],abandon=False)
        v = np.zeros(c.N,dtype=np.int8)
        v[:2351]=-1
        r,ids = c.specialize("union",spec,[v])
        self.assertEqual(r["lengths"],[3072,5120])
        self.assertEqual(r["spends"],[3,3])
        self.assertTrue((ids[:2351]<2351).all())
        v[:]=-1
        self.assertEqual(c.specialize("union",spec,[v]),(None,None))

    def test_all_arms(self):
        # No real training data or fitted policies.
        uniform = dict(census=0,lengths=[1024],spends=[10],abandon=False)
        rules = {a:dict(uniform,census=128) for a in c.ARMS[3:]}
        rules["uniform"]=uniform
        rules["bet"]=dict(census=0,kind="bet",lengths=[1024])
        plan = dict(target=c.N-20,start=40,late=44,rules=rules)
        def fake_forward(net,panel,i,j):
            z = np.zeros((j-i,10),np.float32)
            z[:,0]=1
            return panel[1][i:j].numpy()!=0,z
        panel = torch.zeros(c.N,1),torch.zeros(c.N,dtype=torch.long)
        with patch.object(c,"make",return_value=(None,None)), patch.object(c,"update"), \
                patch.object(c,"forward",side_effect=fake_forward):
            for arm in c.ARMS:
                r = c.trial("fashion",96000,arm,panel,panel,plan)
                billed = sum(r[k] for k in ["extraction_ns","repack_ns","sorting_ns","packing_ns"])
                self.assertEqual(r["elapsed_ns"],billed+sum(x["wall_ns"] for x in r["rows"]))
                self.assertTrue(all(x["hit"]==(44 if arm=="late" else 40) for x in r["rows"]))
                self.assertEqual(r["switched"],arm in c.ARMS[3:])
            panel[1][:]=1
            row = c.trial("fashion",96000,"margin",panel,panel,plan)
            self.assertFalse(row["switched"])
            self.assertTrue(all(x["hit"] is None for x in row["rows"]))


if __name__=="__main__":
    unittest.main()
