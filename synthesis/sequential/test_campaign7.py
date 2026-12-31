from collections import Counter
from itertools import permutations
import unittest

import campaign7 as c


class Campaign(unittest.TestCase):
    def test_draws(self):
        groups=[list(range(500)) for _ in range(20)]
        old=c.f.stratified(groups,'develop')
        group=c.fresh(groups,'develop')
        self.assertEqual(len(group['train']),600)
        self.assertEqual(len(group['test']),800)
        combined=group['train']+group['test']
        self.assertEqual(len(set(combined)),1400)
        self.assertTrue(set(combined).isdisjoint(old['train']+old['dev']))

    def test_deck(self):
        rows=list(c.design())
        self.assertEqual([x[0] for x in rows],list(range(76000,76600)))
        self.assertEqual(Counter(x[1] for x in rows),{k:200 for k in c.FOLDS})
        for i in range(0,len(rows),6):
            square=[r[2] for r in rows[i:i+6]]
            for position in zip(*square):
                self.assertCountEqual(position,c.ARMS)
            self.assertCountEqual([(a,b) for row in square for a,b in zip(row,row[1:])],
                                  permutations(c.ARMS,2))

    def test_ignore_only_clocks(self):
        a=dict(ns=1,init_ns=2,outer_ns=3,plan_ns=4,hit=5,columns=6)
        b=dict(a,ns=60,init_ns=15,outer_ns=71,plan_ns=3)
        self.assertTrue(c.same_decision(a,b))
        self.assertFalse(c.same_decision(a,dict(b,hit=6)))
        self.assertFalse(c.same_decision(a,dict(b,columns=2)))
        self.assertFalse(c.same_decision(a,dict(b,lost=1)))
