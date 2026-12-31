"""No data or training is required for these design tests."""
import unittest
from unittest.mock import Mock, patch

import numpy as np
from design_warm import (ARMS, REPEATS, TASKS, N, af, indices, key_digest,
                         orders, seed, split_digest)
from runner import BoundaryStore, attempt, c


class RunnerTests(unittest.TestCase):
    def test_rotation_and_input_separation(self):
        starts = set()
        for task in TASKS:
            order = np.array(list(orders(task)))
            self.assertEqual(order.shape,(20,10))
            for group in np.split(order,2):
                for column in group.T:
                    self.assertEqual(set(column),set(ARMS))
            for i in range(REPEATS):
                starts.update(range(seed(task,i),seed(task,i)+8))
            orig = np.random.default_rng(945910+TASKS.index(task)).permutation(60000)
            before = orig[-2*N:]
            after = orig[indices(task)]
            self.assertEqual(split_digest(task),key_digest(after))
            self.assertEqual(len(set(after)),35424)
            self.assertFalse(set(before).intersection(after))
            self.assertFalse(set(after[:-N]).intersection(after[-N:]))
        self.assertEqual(len(starts),320)

    def test_store(self):
        make = Mock(wraps=c.search.cutoffs)
        store = BoundaryStore(make)
        a = store.read(12,6,4,1)
        b = store.read(12,6,4,1)
        self.assertIs(a,b)
        store.read(12,6,4,2)
        self.assertEqual([r["new"] for r in store.receipt()],[True,False,True])
        self.assertEqual(len(store.receipt()),0)
        self.assertEqual(store.read(12,6,4,1),a)
        self.assertFalse(store.receipt()[0]["new"])
        self.assertEqual(make.call_count,2)

    def test_paired_arms(self):
        uniform = dict(census=0,lengths=[1024],spends=[10],abandon=False)
        rules = {a:dict(uniform,census=128) for a in c.ARMS[3:]}
        rules["uniform"] = uniform
        rules["bet"] = dict(census=0,kind="bet",lengths=[1024])
        plan = dict(target=N-20,start=40,late=44,rules=rules)
        def forward(net,panel,i,j):
            z = np.zeros((j-i,10),np.float32)
            z[:,0] = 1
            return panel[1][i:j].numpy()!=0,z
        panel = c.torch.zeros(N,1),c.torch.zeros(N,dtype=c.torch.long)
        stores = {}
        with patch.object(c,"update"),patch.object(c,"forward",side_effect=forward):
            for i in range(2):
                rows = {}
                for arm in ARMS:
                    row = attempt(stores,"fashion",i,arm,panel,panel,plan)
                    rows[arm] = row
                    self.assertEqual(row["store_ns"]>0,arm not in ("full","late"))
                    self.assertGreaterEqual(row["packing_ns"],row["store_ns"])
                    self.assertEqual(row["elapsed_ns"],sum(r["wall_ns"] for r in row["rows"])+
                                     sum(row[k] for k in af.a.BILLED))
                    if i:
                        self.assertFalse(any(v["new"] for v in row["table_log"]))
                for a,b in (("margin","legacy"),("uniform","python_uniform")):
                    self.assertEqual(af.transcript(rows[a]),af.transcript(rows[b]))
                    self.assertEqual(rows[a]["table_log"],rows[b]["table_log"])
                    self.assertIsNot(stores["fashion",a],stores["fashion",b])


if __name__=="__main__":
    unittest.main()
