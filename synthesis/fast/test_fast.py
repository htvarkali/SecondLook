import json
import unittest
from unittest.mock import patch
import numpy as np

import analyze_fast as af
from collect import c, study
import cutoff
from design import COMMON, LATER, ARMS, TASKS, REPEATS, seed, policy, underlying, orders


class FastStudyTests(unittest.TestCase):
    def test_paired(self):
        seeds = set()
        for task in TASKS:
            rows = np.array(list(orders(task)))
            self.assertEqual(rows.shape,(24,12))
            for block in np.split(rows,2):
                for col in block.T:
                    self.assertEqual(set(col),set(ARMS))
            for i in range(24):
                base = seed(task,i)
                seeds.update(range(base,base+8))
        self.assertEqual(len(seeds),384)

    def test_synthetic_arms(self):
        uniform = dict(census=0,lengths=[1024],spends=[10],abandon=False)
        rules = {a:dict(uniform,census=128) for a in c.ARMS[3:]}
        rules["uniform"] = uniform
        rules["bet"] = dict(census=0,kind="bet",lengths=[1024])
        plan = dict(target=c.N-20,start=40,late=44,rules=rules)
        def forward(net,panel,i,j):
            z = np.zeros((j-i,10),np.float32)
            z[:,0] = 1
            return panel[1][i:j].numpy()!=0,z
        panel = c.torch.zeros(c.N,1),c.torch.zeros(c.N,dtype=c.torch.long)
        records = {}
        args = set()
        prices = dict.fromkeys(range(1,c.N+1),1)
        with patch.object(c,"update"),patch.object(c,"forward",side_effect=forward):
            for arm in ARMS:
                with patch.object(study,"cutoffs",c.search.cutoffs if arm=="legacy" else cutoff.cutoffs):
                    row = c.trial("fashion",141000,underlying(arm),panel,panel,policy(plan,arm))
                row["variant"] = arm
                if arm=="full":
                    full = row
                if arm=="margin":
                    example = row
                if arm=="legacy":
                    self.assertEqual(af.transcript(row),af.transcript(example))
                tally = af.checks(row,full,"fashion",141000,arm,plan,prices,args)
                self.assertEqual(tally["verified"],8)
                self.assertEqual(tally["first_differences"],8 if arm in LATER else 0)
                self.assertEqual(tally["late_grid_changes"],0)
                records[arm] = [tally]*REPEATS
        self.assertGreater(af.check_tables(args),0)
        summary = af.summarize(records,"fashion",True)
        self.assertEqual(summary["primary_vs"]["late"]["strict"]["undefined"],20000)
        json.dumps(summary,allow_nan=False)

    def test_paired_gates(self):
        def synthetic(arm):
            return af.Counter(elapsed_ns=95 if arm=="margin" else 100,verified=8,strict=8)
        sample = {arm:[synthetic(arm) for _ in range(REPEATS)] for arm in ARMS}
        r = af.summarize(sample,"kmnist",True)
        self.assertTrue(r["systems"] and r["strongest"])
        self.assertFalse(r["later"])
        sample["votes"][0]["first_differences"] = 1
        self.assertFalse(af.summarize(sample,"kmnist",True)["method"])
        self.assertFalse(af.summarize(sample,"kmnist",False)["systems"])


if __name__=="__main__":
    unittest.main()
