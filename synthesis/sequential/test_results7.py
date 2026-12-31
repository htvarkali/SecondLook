"""Regression checks on public evidence. No access to image or speech features."""
import itertools
import unittest
import numpy as np

import analysis7 as a
import record_report
import reuse
import segment_report


class Studies(unittest.TestCase):
    def test_regenerate(self):
        p=a.audit_plan()
        first=a.analyze(p,a.audit_runs(p))
        second=segment_report.analyze()
        third=record_report.analyze()
        for name,lines in (
                ('REPORT',a.report(p,*first)),('SEGMENTS',segment_report.report(*second)),
                ('TRANSFER',record_report.report(*third)),('REUSE',reuse.report())):
            self.assertEqual((a.HERE/(name+'.md')).read_text(),'\n'.join(lines)+'\n')
        self.assertEqual([sum(x['checks'] for x in rows[0]) for rows in (first,second,third)],
                         [308525,812152,324106])
        self.assertEqual(sum(x['wins'] for x in first[2]),0)
        for x in second[1]:
            self.assertEqual(x['stream']!='mixed',x['passed'])
        self.assertEqual(sum(x['win'] for x in third[1]),0)
        self.assertEqual(sum(x['diff'] for x in second[0] if x['arm']=='LateBlock'),111)

    def test_reuse(self):
        for _,_,base,x,_,cold,m in reuse.summarize():
            if m is None:
                self.assertGreaterEqual(x,.97*base)
            else:
                self.assertLessEqual(cold+m*x,.97*(cold+m*base))
                self.assertGreater(cold+(m-1)*x,.97*(cold+(m-1)*base))
        with self.assertRaises(ValueError):
            reuse.amortize(-1,10,7)

    def test_undefined(self):
        x=np.array([4,6])
        d,lo,hi=a.contrast(x,x,np.array([True,False]),np.array([[1,1],[0,1],[0,0]]))
        self.assertEqual((d,lo,hi),(0,-np.inf,np.inf))

    def test_rival_information(self):
        """All row rival sets on up to four labels, one row per truth."""
        for c in range(2,5):
            choices=[[set(j for j in range(c) if mask>>j&1)
                      for mask in range(1<<c) if not mask>>i&1] for i in range(c)]
            seen={}
            for rivals in itertools.product(*choices):
                counts=tuple(map(len,rivals))
                hits=counts.count(0)
                n1=counts.count(1)
                exact=[]
                loose=[]
                for j in range(c):
                    possible=sum(i==j or not (rivals[i]-{j}) for i in range(c))
                    self.assertEqual(possible,hits+int(counts[j]>0)+rivals.count({j}))
                    exact.append(possible)
                    loose.append(sum(i==j or r<=1 for i,r in enumerate(counts)))
                self.assertEqual(sum(loose)-sum(exact),(c-2)*n1)
                relaxed,prior=seen.setdefault(counts,(loose,[0]*c))
                self.assertEqual(relaxed,loose)
                seen[counts]=relaxed,list(map(max,prior,exact))
            self.assertTrue(all(x==y for x,y in seen.values()))
