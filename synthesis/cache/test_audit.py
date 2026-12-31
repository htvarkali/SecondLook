"""Small synthetic receipts only. No device or study data needed."""
from collections import Counter
import json
import unittest
from unittest.mock import patch

import numpy as np

import audit as a
import bet

N = a.N
UNIFORM = dict(census=0,lengths=[1024],spends=[10],abandon=False)
PRICES = {n:n for n in range(1024,N+1,1024)}


def check(step,err,chunks):
    return dict(step=step,train_ns=1,check_ns=1,rejected=False,chunks=chunks,
                errors=np.packbits(err).tobytes().hex())


def synthetic(arm):
    """Two full checks, the first also passes. Late incurs a one-grid delay."""
    errors = np.zeros(N,np.uint8)
    errors[10] = 1
    score = -errors.astype(np.int8)
    rule = dict(UNIFORM,census=1)
    plan = dict(start=172,late=176,target=N-1,rules={"uniform":UNIFORM,"votes":rule})
    if arm in ("single","margin"):
        score = np.where(errors,-1,1).astype(np.float32)
        plan["rules"][arm] = rule
    if arm=="union":
        plan["rules"][arm] = rule
    if arm=="bet":
        plan["rules"][arm] = dict(kind="bet",lengths=[1024],census=0)
    screened = arm not in ("full","late")
    switch = screened and arm!="uniform"
    record = dict(arm=arm,task="fashion",base=0,switched=switch,packing_ns=int(screened),
                  extraction_ns=int(switch),sorting_ns=int(switch),repack_ns=int(switch),
                  scores=[dict(dtype=score.dtype.str,hex=score.tobytes().hex())]*2 if switch else [],
                  elapsed_ns=24+int(screened)+3*int(switch),rows=[])
    for i in range(8):
        chunks = [1024,N-1024] if screened else [N]
        if switch and i>=2:
            sample = (errors[np.random.default_rng(540000).permutation(N)]
                      if arm=="bet" else np.roll(errors,-10))
        elif screened:
            sample = errors[np.random.default_rng(430000).permutation(N)]
        else:
            sample = errors
        first = 176 if arm=="late" else 172
        checks = [check(first,sample,chunks)]
        if arm=="full":
            checks.append(check(176,sample,chunks))
        record["rows"].append(dict(seed=i,setup_ns=1,wall_ns=3,total_ns=1+2*len(checks),
                                   hit=first,checks=checks))
    return record,plan


def run_audit(record,plan):
    return a.campaign_audit(record,synthetic("full")[0],plan,PRICES,"fashion",record["arm"],0)


class AuditTests(unittest.TestCase):
    def test_snapshot_delays_and_anchor_costs(self):
        for name in a.ARMS:
            counts = run_audit(*synthetic(name))
            self.assertEqual(counts["strict"],0 if name=="late" else 8)
            self.assertEqual(counts["verified"],8)
            self.assertEqual(counts["delay_updates"],32 if name=="late" else 0)
            self.assertEqual(counts["disagreements"],0)
            self.assertEqual(counts["items"],N*8)
            self.assertEqual(counts["cache_entries"],2 if name in a.ARMS[3:] else 0)
            self.assertEqual(counts["elapsed_ns"],sum(counts[k] for k in a.COMPONENTS))

    def test_wrong_rejection_and_missing_hit(self):
        errors = np.zeros(N,np.uint8)
        errors[:10] = 1
        q = check(176,errors[:1024],[1024])
        q["rejected"] = True
        row = dict(setup_ns=1,checks=[q],hit=None,total_ns=3,wall_ns=3)
        summary = a.row_audit(row,{176:errors},176,10,UNIFORM,np.arange(N),None,False,PRICES)
        self.assertEqual(summary["false_rejects"],1)
        self.assertEqual(summary["lost"],1)
        self.assertEqual(summary["first_differences"],1)
        self.assertEqual(summary["verified"],0)
        self.assertEqual(summary["items"],1024)
        self.assertEqual(summary["disagreements"],0)

    def test_no_anchor_retains_uniform(self):
        for arm in a.ARMS[3:]:
            record,plan = synthetic(arm)
            plan["target"] = N
            record.update(switched=False,sorting_ns=0,repack_ns=0,extraction_ns=0,scores=[],
                          elapsed_ns=41)
            for row in record["rows"]:
                # No anchor hit. Reject each check quickly if the sole error
                # appears in the first batch, then run all the way to 176.
                err = np.zeros(N,np.uint8)
                err[10] = 1
                ordered = err[np.random.default_rng(430000).permutation(N)]
                reject = bool(ordered[:1024].sum())
                checks = [check(k,ordered[:1024] if reject else ordered,
                                [1024] if reject else [1024,N-1024]) for k in (172,176)]
                for q in checks:
                    q["rejected"] = reject
                row.update(hit=None,wall_ns=5,total_ns=5,checks=checks)
            counts = run_audit(record,plan)
            self.assertEqual(counts["switches"],0)
            self.assertEqual(counts["verified"],0)
            self.assertEqual(counts["disagreements"],0)

    def test_reject_bad_receipts(self):
        for problem in ("cache","charges","clock","decision","seeds"):
            record,plan = synthetic("votes")
            first = record["rows"][0]
            if problem=="cache":
                record["scores"][0]["hex"] = bytes(N).hex()
            elif problem=="charges":
                record["elapsed_ns"] -= 1
            elif problem=="clock":
                first["total_ns"] -= 1
            elif problem=="decision":
                first["checks"][0]["rejected"] = True
            else:
                first["seed"] += 1
            with self.assertRaises(ValueError,msg=problem):
                run_audit(record,plan)

    def test_shift_and_drop(self):
        s = dict(census=1000,lengths=[1024,11264],spends=[7,3])
        x = np.zeros(N,np.int8)
        x[:1025] = -1
        rule = a.union_rule(s,[x,x])
        self.assertEqual(rule,dict(census=1025,lengths=[2048],spends=[7]))
        x[:] = -1
        self.assertIsNone(a.union_rule(s,[x]))

    def test_margin_ties_and_fresh_permutation(self):
        x = np.zeros(N,np.float32)
        x[[1000,7]] = -1
        order = a.layout(13,2,a.ranks([x]))
        self.assertEqual(list(order[:2]),[7,1000])
        ids = np.random.default_rng(13).permutation(N)
        np.testing.assert_array_equal(order[2:],ids[x[ids]==0])
        with self.assertRaises(ValueError):
            a.validate_score(x,np.zeros(N,np.uint8),False)

    def test_development_forecast_and_scores(self):
        # Uniformly one error. Every row passes under the median target, while
        # the raw all-correct development run never passes and goes to horizon.
        err = np.zeros(N,np.uint8)
        err[0] = 1
        checks = [check(k,err,[N]) for k in a.GRID]
        elapsed = 1+2*len(checks)
        rows = [dict(seed=seed,checks=checks,hit=None,setup_ns=1,total_ns=elapsed,wall_ns=elapsed)
                for seed in range(93500,93514)]
        margin = np.ones(N,np.float32)
        margin[0] = -1
        scores = dict(dtype=margin.dtype.str,hex=margin.tobytes().hex())
        dev = dict(rows=rows,prices={n:[n]*12 for n in PRICES},margins=[scores,scores])
        rule = dict(UNIFORM,predicted_ns=N,predicted_images=N)
        rules = dict.fromkeys(a.ARMS[2:],rule)
        rules["union"] = dict(rule,census=1)
        rules["bet"] = dict(kind="bet",census=0,lengths=[1024],predicted_ns=N,predicted_images=N)
        expected = {k:2+N+(0 if k in ("full","late") else 1+int(k in ("union","bet")))
                    for k in a.ARMS}
        plan = dict(target=N-1,anchors=[93500,93501],start=40,late=40,hits=12,checks=12,
                    rules=rules,predicted_ns=expected,material_ns=dict.fromkeys(rules,[8]*4),
                    development_ns=1)
        with patch.object(a,"compressed",return_value=dev):
            self.assertEqual(a.development("fashion",plan,True),PRICES)
            plan["predicted_ns"]["votes"] += 2
            with self.assertRaises(ValueError):
                a.development("fashion",plan)

    def test_rebuild_wealth(self):
        rng = np.random.default_rng(124)
        sizes = [1024,2048,4096]
        for p in (.0,.30,.35,.70,1.):
            pred = rng.integers(3,size=N)*.5
            err = (rng.random(N)<p).astype(np.uint8)
            wealth = bet.wealth(err,pred,3700,pred.sum())
            stop = next((n for n in sizes if wealth[n-1]>=100.000001),None)
            pieces,rejected = a.betting(err[:stop],pred,3700,sizes)
            self.assertEqual((sum(pieces),rejected),(stop or N,stop is not None))

    def test_pairing_and_invalid_replicates(self):
        w = np.arange(1,17)
        h = (w>1).astype(int)
        samples = np.array([[0]*16,[1]*16,list(range(16))])
        stats = a.contrast((w,h),(2*w,h),samples)
        self.assertEqual(stats,dict(percent=50.,ci975=[50.,50.],undefined=1,halves=[50.,50.]))

    def test_gate_and_duplicate(self):
        p = dict(start=172,late=176,development_ns=55,predicted_ns=dict.fromkeys(a.ARMS,12),
                 rules=dict.fromkeys(a.ARMS[2:],UNIFORM))
        logs = {arm:[Counter(verified=6,strict=6,elapsed_ns=90 if arm=="margin" else 100,
                             training_ns=90 if arm=="margin" else 100,items=N)]*16 for arm in a.ARMS}
        report = a.summarize("fashion",p,logs)
        json.dumps(report,allow_nan=False)
        self.assertTrue(report["pass_complete"])
        self.assertFalse(report["distinct_gate"])
        arms = report["arms"]
        comparisons = report["primary_vs"]
        self.assertAlmostEqual(sum(comparisons["full"]["component_savings_ms_per_hit"].values()),
                               arms["full"]["ms_per_hit"]-arms["margin"]["ms_per_hit"],places=12)
        comparisons["late"]["ci975"][0] = 0.
        result = a.outcome(arms,comparisons,[])
        self.assertTrue(result["pass_gate"])
        self.assertFalse(result["pass_complete"])
        arms["bet"]["first_differences"] = 1
        self.assertFalse(a.outcome(arms,comparisons,[])["pass_gate"])
        arms["bet"]["first_differences"] = 0
        arms["full"]["verified"] = 95
        self.assertFalse(a.outcome(arms,comparisons,[])["pass_gate"])


if __name__ == "__main__":
    unittest.main()
