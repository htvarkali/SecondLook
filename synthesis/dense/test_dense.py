"""Run every billing and reconstruction path on synthetic inputs."""
import unittest
from unittest.mock import patch

import torch
import model
import run_dense as run
from audit_dense import check_group, allocation


def tiny(seed,size,rate):
    net = model._network(seed,(16,))
    return net, torch.optim.SGD(net.parameters(),lr=rate), model._batches(seed,size,184)


class TestRoundTrip(unittest.TestCase):
    def test_all_arms(self):
        torch.set_num_threads(1)
        generator = torch.Generator().manual_seed(701)
        def fake(n):
            return torch.randn(n,54,generator=generator),torch.randint(7,(n,),generator=generator)
        train,panel = fake(24000),fake(model.N)
        rules = {a:dict(census=0,lengths=[2048],spends=[10],abandon=False)
                 for a in run.engine.TESTS}
        rules.update({a:dict(lengths=[2048,6144]) for a in ("fixed","move","proxy","late_move")})
        for target in (11000,512):
            plan = dict(schedule=[80,144],late=120,rate=.01,target=target,rules=rules)
            limits,prices = run.setup(plan)
            order = next(run.rotation())
            with patch.object(run,"prepare",tiny):
                group = {a:run.trial(run.BASE,train,panel,a,plan,limits.get(a),
                                     allocation(prices.get(a,0),0)) for a in order}
            record = dict(run.engine.compress(group),order=order,index=0,prices=prices)
            checked = check_group(record,0,plan,prices)
            for a in order:
                self.assertEqual(checked[a]["hit"],group[a]["hit"])
                self.assertTrue((checked[a]["hit"] is None)==(target==11000))
            record["rows"]["quota"]["checks"][0]["read"] = -1
            with self.assertRaises((ValueError,AssertionError)):
                check_group(record,0,plan,prices)
