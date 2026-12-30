"""Pure counterexamples and isolated end-to-end replay with synthetic tensors."""
from copy import deepcopy
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from . import study
from .policy import quantile, repair, fit, optimize, deficit, deploy, rate_choice
from .test_training import toy


def path(*times):
    return dict(steps=80,target=364,checks=[(t,364 if t in times else 361) for t in range(0,81,5)],
                hit=min(times) if times else None,validation_ns=1700,elapsed_ns=9700)


class TestPolicy(TestCase):
    def test_lost_transient_and_late_recovery(self):
        # Both paths have the same dense hit time. One recovers even if the schedule skips it.
        a, b = path(5), path(5,80)
        self.assertEqual(optimize([a,b],1,1000),[0,5,80])
        self.assertEqual(optimize([b,path()],1,1000),[0,80])
        self.assertEqual(optimize([path()],1,1),list(range(0,81,5)))
        self.assertEqual(optimize([path(0)],1,1),[0,80])

    def test_order_statistic_and_ties(self):
        for m in range(129):
            k = ceil(19*(m+1)/20)
            self.assertEqual(quantile(list(range(m))[::-1],320),k-1 if k<=m else 320)
        self.assertEqual(repair([0,80],[70,5],[70]*18),[0,5,70,80])
        self.assertEqual(repair([0,80],[70,5],[70]*19),[0,70,80])
        self.assertEqual(quantile([1]*38+[9],320),1)

    def test_calibration_and_online_policy(self):
        paths = [path(40),path(50,80),path()]
        rows = [dict(path(45),stats=[[.3,50]]*45) for _ in range(19)]
        spec = fit(paths,rows)
        self.assertEqual(spec["deficit"],70)
        self.assertIn(45,spec["repaired"])
        self.assertEqual(spec["tail"],[0]+list(range(45,81,5)))
        rule = deploy(spec,"Adaptive")
        self.assertEqual(deficit(0,[]),0)
        self.assertTrue(rule(5,[[1,50]]*5,[]))
        self.assertFalse(rule(5,[[1,49]]*5,[]))
        self.assertEqual(fit(paths,[])["deficit"],320)

    def test_pilot_choice_and_failure_cost(self):
        example = [dict(hit=h,lr=r,elapsed_ns=t) for h,r,t in [(5,.01,10),(None,.01,12),(10,.02,20)]]
        self.assertEqual(rate_choice(example),.02)
        self.assertEqual([rate_choice(study.pilots(t)) for t in study.tr.TASKS],[.012,.003])

    def test_pipeline_and_integrity(self):
        panel = toy(364)[0]
        panel = (panel[0],panel[1],panel[1])
        def inputs(task,root):
            return panel,364 if task=="letter" else 477
        phases = dict(fit=2,calibrate=2,test=2,warm=2)
        with TemporaryDirectory() as folder, patch.object(study.tr,"load",inputs), \
                patch.object(study,"PHASES",phases), patch("pace.analysis.N",2):
            folder = Path(folder)
            study.develop(folder,folder)
            study.evaluate(folder,folder)
            study.replay(folder)
            with self.assertRaises(FileExistsError):
                study.evaluate(folder,folder)
            lock = study.verify(folder)
            shadows = study.read(folder/"shadow.jsonl")
            rows = study.read(folder/"paired.jsonl")
            drift = deepcopy(rows)
            drift[0]["position"] = 4
            with self.assertRaises(ValueError):
                study.audit(drift,shadows,lock)
            shadows[0]["checks"][0][1] += 1
            with self.assertRaises(ValueError):
                study.audit(rows,shadows,lock)
            with (folder/"paths.jsonl").open("a") as out:
                out.write(" ")
            with self.assertRaises(ValueError):
                study.verify(folder)
