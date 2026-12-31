"""Small end-to-end checks on synthetic inputs, never on the benchmark corpus."""
import unittest
from unittest.mock import patch
import json

import numpy as np
import torch
from network import N, GRID, TASKS, prepare, update, read
import engine as e
from fitting import schedules
from audit_scale import audit_group


def fixture():
    uniform = dict(census=0,lengths=[4096,8192],spends=[5,5],abandon=False)
    return dict(rate=.025,target=N-100,late=96,schedule=[120,136],
                rules=dict(uniform=uniform, single=dict(uniform,census=1024),margin=dict(uniform,census=2048),
                           **{k:dict(lengths=[1024,4096,8192]) for k in ("move","fixed","late_move")}))


class Controls(unittest.TestCase):
    def test_actual_classifier_shapes(self):
        x = torch.arange(32,dtype=torch.int32).repeat(30000,1)
        y = torch.arange(len(x))%4
        for j,t in enumerate(TASKS):
            net,opt,idx = prepare(t,197,len(x),.025)
            self.assertEqual(sum(p.numel() for p in net.parameters()),[2105988,3187460][j])
            update(net,opt,(x,y),idx[0])
            self.assertEqual(read(net,(x,y),0,12)[1].shape,(12,4))

    def test_scheduling(self):
        row = dict(setup=1,train=[1]*16,checks=[10]*16)
        acc = np.arange(len(GRID))[None,:]
        self.assertEqual(schedules(acc,[row],8),(128,[128],20.0))

    def test_balance(self):
        for task in TASKS:
            rows = np.array(list(e.rotation(task)))
            for group in np.split(rows,2):
                for column in group.T:
                    self.assertEqual(set(column),set(e.ARMS))

    def test_roundtrip(self):
        panel = torch.arange(N)[:,None],torch.zeros(N,dtype=torch.long)
        plan = fixture()
        rules = {a:e.build(plan,a) for a in e.TESTS}
        for passing in (112,184,1000):
            def fake_update(state,*_):
                state[0]+=1
            def fake_read(state,layout,i,j):
                limit = 0 if state[0]>=passing else 500+(state[0]%3)
                err = layout[0][i:j,0].numpy()<limit
                scores = np.zeros((len(err),4),np.float32)
                scores[:,0] = np.where(err,-1,1)
                return err,scores
            with patch.object(e,"prepare",side_effect=lambda *a:([0],None,range(184))), \
                 patch.object(e,"read",side_effect=fake_read),patch.object(e,"update",side_effect=fake_update):
                group = {}
                for arm in e.ARMS:
                    limits,price = rules.get(arm,(None,0))
                    group[arm] = e.trial("average",520000,panel,panel,arm,plan,limits,e.charge(price,0))
                raw = json.loads(json.dumps(e.compress(group)))
                result = audit_group(raw,"average",0,plan,{k:v[1] for k,v in rules.items()})
                self.assertTrue(all(not row["mismatch"] for row in result.values()))
                self.assertEqual(result["move"]["hit"],passing if passing<=184 else None)
                self.assertEqual(result["schedule"]["hit"],120 if passing==112 else None)


if __name__=="__main__":
    unittest.main()
