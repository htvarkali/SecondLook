"""Synthetic trajectories produced by the real serializer, with no model training."""
import copy
from hashlib import sha256
from itertools import count
import unittest
from unittest.mock import patch

import numpy as np

import audit_scale as audit
import engine
from network import torch

N = audit.N
PRICES = {arm: 23 for arm in audit.TESTS}


def synthetic(passing=96):
    # ID-dependent errors move between checks. Margins have many ties.
    panel = (torch.arange(N), torch.zeros(N, dtype=torch.long))
    exact = {"lengths": [1024, 4096, 8192]}
    basic = dict(census=0, lengths=[1024, 4096], spends=[4, 6], abandon=True)
    rules = dict(uniform=basic, single=dict(basic, census=128, lengths=[1024], spends=[10]),
                 margin=dict(basic, census=256), move=exact, fixed=exact, late_move=exact)
    plan = dict(target=N-64, late=72, schedule=[64, 80], rate=.01, rules=rules)

    def update(state, _opt, _train, step):
        state["step"] = step

    def read(state, layout, start, end):
        ids = layout[0][start:end].numpy()
        width = 16 if state["step"] >= passing else 2500
        errors = (37*ids + 79*state["step"]) % N < width
        logits = np.zeros((len(ids), 4), dtype=np.float32)
        logits[:, 0] = np.where(errors, -1, 1)*(1+ids % 13)
        return errors, logits

    def model(*args):
        return {}, None, range(1, audit.GRID[-1]+1)

    rows = {}
    with patch.object(engine, "prepare", model), patch.object(engine, "update", update), \
         patch.object(engine, "read", read), patch.object(engine, "clock", count().__next__):
        for arm in audit.ARMS:
            limits = engine.tables(plan["target"], rules[arm]) if arm in PRICES else None
            share = engine.charge(PRICES.get(arm, 0), 0)
            rows[arm] = engine.trial("average", 520000, panel, panel, arm, plan, limits, share)
    return engine.compress(rows), plan


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record, cls.plan = synthetic()

    def audit(self, record):
        return audit.audit_group(record, "average", 0, self.plan, PRICES)

    def test_full_tail_order_and_shares(self):
        stats = self.audit(self.record)
        self.assertEqual(stats["full"]["first"],96)
        self.assertEqual(stats["full"]["items"],5*N)
        self.assertEqual(stats["full"]["ns"],1+5*3)
        self.assertEqual(stats["uniform"]["setup_ns"],1+2)
        self.assertEqual(stats["uniform"]["order_ns"],1+5)
        self.assertEqual(stats["schedule"]["train_ns"],2+1)
        self.assertIsNone(stats["schedule"]["hit"])
        self.assertTrue(all(stats[a]["hit"] == 96 for a in audit.ARMS if a != "schedule"))
        self.assertLess(stats["move"]["items"],5*N)

    def test_immediate_and_no_hits(self):
        for passing in (64, 999):
            record, plan = synthetic(passing)
            stats = audit.audit_group(record,"average",0,plan,PRICES)
            self.assertEqual(stats["full"]["hit"],64 if passing==64 else None)
            self.assertEqual(stats["late_move"]["hit"],72 if passing==64 else None)
            self.assertEqual(stats["full"]["items"],N if passing==64 else len(audit.GRID)*N)

    def test_forged_rows(self):
        for arm, key, bad in (("full","seed",1),("late","hit",80),("fixed","priority",None),
                              ("schedule","tail",0),("margin","share",1),("move","sort",1)):
            record = copy.deepcopy(self.record)
            record["rows"][arm][key] = bad
            with self.subTest(arm=arm,key=key), self.assertRaises(ValueError):
                self.audit(record)

    def test_forged_checks_and_margins(self):
        for arm, key, bad in (("move","step",85),("move","reorder",0),
                              ("move","chunks",[25,100]),("move","digest","0"*64),
                              ("margin","train",-1),("fixed","flips",[0,0]),
                              ("single","flips",[0])):
            record = copy.deepcopy(self.record)
            record["rows"][arm]["checks"][1][key] = bad
            with self.subTest(arm=arm,key=key), self.assertRaises(ValueError):
                self.audit(record)
        record = copy.deepcopy(self.record)
        record["margins"][next(iter(record["margins"]))] = "00"*N*4
        with self.assertRaises(ValueError):
            self.audit(record)

    def test_flip_counted_against_full(self):
        record = copy.deepcopy(self.record)
        q = record["rows"]["late"]["checks"][0]
        q["flips"] = [10]
        bits = audit.ref.bits(record["full"]["72"])
        bits[10] ^= 1
        q["digest"] = sha256(np.packbits(bits).tobytes()).hexdigest()
        self.assertEqual(self.audit(record)["late"]["mismatch"],1)


if __name__ == "__main__":
    unittest.main()
