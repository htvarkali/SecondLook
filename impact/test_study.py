import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import study, training, analysis
from .training import ARMS, TASKS, seed_of


def toy(name, root=None):
    g = torch.Generator().manual_seed(59502 + TASKS.index(name))
    x = torch.randn(600,12,generator=g)
    y = torch.randint(26,(600,),generator=g)
    return (x[:400],y[:400]), (x[400:500],y[400:500]), (x[500:],y[500:])


class TestStudy(unittest.TestCase):
    def test_no_seed_overlap(self):
        values = [seed_of(t,s,i) for t in TASKS for s in training.SPLITS for i in range(128)]
        self.assertEqual(len(set(values)),len(values))
        self.assertEqual(len(list(study.order())),64*2*8)

    def test_ties_take_priority(self):
        for arm in ("Record","Continue"):
            r = training.attempt("letter",toy("letter"),"check",1,0.,arm)
            self.assertEqual(r["stop"],0)
            self.assertEqual(r["probe_ns"],0)

    def test_record_does_not_change_updates(self):
        cpu = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            r = training.attempt("letter",toy("letter"),"check",0,2.)
            for goal in (.03,.05,.10):
                t = training.attempt("letter",toy("letter"),"check",0,goal,"Continue")
                hit = next((i*5 for i,v in enumerate(r["accuracy"]) if v>=goal),None)
                self.assertEqual(t["stop"],80 if hit is None else hit)
                self.assertEqual(t["solved"],hit is not None)
        finally:
            torch.set_num_threads(cpu)

    def test_source_coverage(self):
        sources = study.source_hashes()
        for path in ("extensions/training.py","extensions/decisions.py","extensions/study.py",
                     "frontiers/transfer/experiment.py","frontiers/comparisons/benchmark.py",
                     "diagnostics/policies/policy.py","impact/filter.py"):
            self.assertIn(path,sources)

    def test_interrupted_timing_is_preserved(self):
        def fail_second(task,data,split,index,target,arm,runtime):
            if split=="test":
                if (folder/"timings.jsonl").stat().st_size:
                    raise InterruptedError("fixture")
                return dict(seed=7)
        with TemporaryDirectory() as tmp, patch.object(study,"panels",toy), \
             patch.object(study,"verify",return_value={k:(None,None) for k in TASKS}), \
             patch.object(study,"attempt",fail_second):
            folder = Path(tmp)
            (folder/"lock.json").write_text("{}")
            with self.assertRaises(InterruptedError):
                study.evaluate_timed(None,folder)
            self.assertTrue((folder/"started.json").is_file())
            self.assertEqual((folder/"timings.jsonl").read_text(),study.encode(dict(seed=7,order=0)))
            with self.assertRaises(FileExistsError):
                study.evaluate_timed(None,folder)

    def test_synthetic_pipeline_and_corruption(self):
        cpu = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with TemporaryDirectory() as tmp, patch.object(study,"panels",toy), \
                 patch.object(study,"N",3), patch.object(analysis,"N",3), \
                 patch.object(study,"FIT",dict(fit=18,tune=10)), \
                 patch.object(study,"goal",lambda k:.07):
                folder = Path(tmp)
                study.develop(None,folder)
                study.evaluate_timed(None,folder)
                study.replay(folder)
                path = folder/"timings.jsonl"
                raw = path.read_text()
                self.assertEqual(len(raw.splitlines()),6*len(ARMS))
                path.write_text(raw.replace('"order":0','"order":1',1))
                with self.assertRaisesRegex(ValueError,"Timing order"):
                    study.replay(folder)
        finally:
            torch.set_num_threads(cpu)


if __name__=="__main__":
    unittest.main()
