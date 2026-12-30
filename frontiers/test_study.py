"""Accounting and deterministic paired-study checks using generated records only."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from . import study
from .comparisons import fit


def rows(cell,split,n):
    target=json.loads((study.ROOT/"transfer/targets.json").read_text())[cell]
    for j in range(n):
        hit=(5,10,15,25,35,None,80)[j%7]
        stop=hit or 80
        signal=[float(j%5)]*24
        yield dict(cell=cell,split=split,index=j,seed=study.seed_of(cell,split,j),method="Record",
                   hit=hit,target=target,stop=stop,scale=.5 if split=="shift" else 1.,
                   accuracy=[0.]*(stop//5)+[float(hit is not None)],
                   secondary=0.75 if hit and split in study.TEST else None,
                   cheap=signal,extra=signal[:4],control=[0.]*4)


class StudyTests(unittest.TestCase):
    def test_undefined_and_identical(self):
        records=[dict(seed=1,success=False,cost=20),dict(seed=2,success=True,cost=15)]
        same=study.paired_interval(records,records,np.array([[1,1],[1,1]]))
        self.assertTrue(same["identical_outcomes"])
        self.assertIsNone(same["lower"])
        changed=[dict(records[0],cost=10),records[1]]
        result=study.paired_interval(changed,records,np.array([[2,0],[1,1]]))
        self.assertEqual(result["undefined"],1)
        self.assertAlmostEqual(result["pct"],100*(25/35-1))
        self.assertIsNone(result["upper"])
        with self.assertRaises(ValueError):
            study.paired_interval(changed,records[::-1],np.ones((2,2)))

    def test_synthetic_full_export_and_replay(self):
        policies, rates = {}, {}
        generated={}
        for cell in study.CELLS:
            for src in study.sources(cell):
                train=[dict(r,cell=src) for r in rows(cell,"fit",32)]
                tune=[dict(r,cell=src) for r in rows(cell,"tune",16)]
                policies[src]=fit(train,tune,trees=2)
                rates[src]=study.rate(policies[src],tune)
            for split,n in study.TEST.items():
                generated[cell,split]=list(rows(cell,split,n))
        with TemporaryDirectory() as td:
            tmp=Path(td)
            study.image.save_records(tmp,"synthetic",generated)
            data=study.load(tmp/"synthetic.jsonl",study.TEST)
            study.tables(tmp,policies,data,rates)
            study.tables(tmp,policies,data,rates)
            with (tmp/"summary.csv").open() as f:
                summaries=list(csv.DictReader(f))
            self.assertEqual(len(summaries),168)
            self.assertEqual(len({r["source"] for r in summaries}),6)
            self.assertEqual(len({r["method"] for r in summaries}),14)
            self.assertIn("Lead descriptive contrast",(tmp/"REPORT.md").read_text())
            tampered=(tmp/"synthetic.jsonl").read_text().splitlines()
            (tmp/"synthetic.jsonl").write_text("\n".join(tampered[:-1]))
            with self.assertRaises(ValueError):
                study.load(tmp/"synthetic.jsonl",study.TEST)


if __name__=="__main__":
    unittest.main()
