"""Separate Wine training, exact fit verification, out-of-sample testing and replay."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import study as image
from diagnostics.policies import evaluate as act
from .comparisons import fit, evaluate
from .frozen_rate import controls, rate
from .transfer.experiment import CELLS, attempt, seed_of

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results"/"wine"
ORIGINAL = ROOT.parent/"extensions"/"results"/"wave-0"
FIT = {"fit":128, "tune":64}
TEST = {"test":256, "shift":64}
DERIVED = ("summary.csv","routing.csv","actions.csv","contrasts.csv","REPORT.md")
PAIRS = (("Selective","SelectiveControl"),("Selective","Wait"),("Wait","WaitAll"),
         ("Paid","PaidControl"),("Paid","Cheap"),("Selective","Cheap"),("Wait","Cheap"))


def collect(counts):
    records = {}
    for cell in CELLS:
        for split,n in counts.items():
            group = []
            for i in range(n):
                row = attempt(cell,split,i)
                row.pop("seconds",None)
                group.append(row)
            records[cell,split] = group
    return records


def load(path, counts):
    targets = json.loads((ROOT/"transfer/targets.json").read_bytes())
    groups = {(cell,split):[] for cell in CELLS for split in counts}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        c,s = row["cell"],row["split"]
        group = groups[c,s]
        i = len(group)
        hit = next((5*j for j,value in enumerate(row["accuracy"]) if value>=targets[c]),None)
        if (row["index"]!=i or row["seed"]!=seed_of(c,s,i) or row["target"]!=targets[c]
                or row["hit"]!=hit or row["scale"]!=(.5 if s=="shift" else 1.)
                or (row["secondary"] is not None)!=(s in TEST and hit is not None)):
            raise ValueError("Mismatched raw record")
        group.append(row)
    if any(len(g)!=counts[s] for (_,s),g in groups.items()):
        raise ValueError("Incomplete cohort")
    return groups


def sources(cell):
    opt = cell.split("_")[-1]
    return (cell, "digits_resmlp_"+opt, "fashion_resmlp_"+opt)


def models(data, trees=128):
    archive = image.verify(ORIGINAL,0,refit=False)
    fitted = {}
    for cell in CELLS:
        for src in sources(cell):
            records = data if src==cell else archive
            fitted[src]=fit(records[src,"fit"],records[src,"tune"],trees=trees)
    return fitted


def manifest(folder, fitted):
    choices = {}
    wine=load(folder/"development.jsonl",FIT)
    archive=image.verify(ORIGINAL,0,refit=False)
    for name,b in sorted(fitted.items()):
        p = b.primary
        choices[name] = dict(spec=p.spec(), base=image.spec(p.base),
                             rate=rate(b,(wine if name in CELLS else archive)[name,"tune"]),
                             control=image.tree_digest(b.control.base.models["TimeRich"])
                             if "TimeRich" in b.control.base.models else None,
                             delay=image.tree_digest(p.delay) if p.delay else None)
    includes = [*ROOT.rglob("*.py"), ROOT/"PROTOCOL.md",ROOT/"transfer/targets.json",
                *[ROOT.parent/"diagnostics/policies"/f for f in ("__init__.py","policy.py")]]
    doc = dict(choices=choices, fit=FIT, scoring=TEST, images=image.digest(ORIGINAL/"lock.json"),
               development=image.digest(folder/"development.jsonl"),
               files={str(p.relative_to(ROOT.parent)):image.digest(p) for p in sorted(includes)})
    return (json.dumps(doc,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()


def verify(folder):
    data = load(folder/"development.jsonl",FIT)
    fitted = models(data)
    if manifest(folder,fitted)!=(folder/"lock.json").read_bytes():
        raise ValueError("Reconstructed policies differ from approved freeze")
    return fitted


def matched(bundle,rows):
    """Reconstruct all deterministic runs and check their totals against the summaries."""
    target = dict(cell=rows[0]["cell"],target=rows[0]["target"])
    by_method = {}
    for p,control in ((bundle.primary,False),(bundle.control,True)):
        records = [dict(r,extra=r["control"]) for r in rows] if control else rows
        for a in act(replace(p,**target),records)[1]:
            name = a["method"]
            if control and name not in ("Paid","Selective"):
                continue
            if control:
                name+="Control"
            by_method.setdefault(name,[]).append(dict(a, method=name, source=p.cell,split=rows[0]["split"]))
    return by_method


def paired_interval(a,b,weights):
    if [r["seed"] for r in a]!=[r["seed"] for r in b]:
        raise ValueError("Unpaired attempts")
    counts = np.array([[x["cost"],int(x["success"]),y["cost"],int(y["success"])]
                       for x,y in zip(a,b,strict=True)],dtype=np.int64)
    work,n,ref,m = (weights@counts).T
    valid = (n>0)&(m>0)&(ref>0)
    # Keep undefined resamples visible. No ratio interval if any denominator fails.
    identical = bool(np.array_equal(counts[:,:2],counts[:,2:]))
    lo = hi = None
    if valid.all() and not identical:
        lo,hi = np.quantile(100*(work*m/(n*ref)-1),[.025,.975]).tolist()
    w,x,r,y = counts.sum(axis=0).tolist()
    return dict(pct=100*(w*y/(x*r)-1) if x*y*r else None, lower=lo, upper=hi,
                undefined=int((~valid).sum()), identical_outcomes=identical,
                gained=int((counts[:,1]>counts[:,3]).sum()),lost=int((counts[:,1]<counts[:,3]).sum()))


def describe(summary, contrasts):
    lines=["# Can the decision transfer to Wine?", "",
           "The experiment compares fitting anew with reusing Digits and Fashion residual-MLP policies. "
           "Source policies receive raw target features without recalibration. The task target itself comes "
           "from a separate Wine pilot. All settings reuse one partition of a small dataset.", "",
           "## Refit and transfer results", "",
           "Charged updates per successful restart. A dash denotes no solves. The rate-matched Random "
           "column divides expected total work by expected solves. There is no wall-clock or population claim.", "",
           "| Split | Optimizer | Fit domain | Cheap | Paid | Selective | SelectiveControl | Random | Wait | WaitAll |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for split in TEST:
        for cell in CELLS:
            for src in sources(cell):
                scores = {r["method"]:r["cost"] for r in summary
                          if (r["cell"],r["split"],r["source"])==(cell,split,src)}
                values=[scores[k] for k in ("Cheap","Paid","Selective","SelectiveControl","Random","Wait","WaitAll")]
                lines.append("| "+" | ".join([split,cell.split("_")[-1],src.split("_")[0]]+
                              ["–" if x is None else f"{x:.3f}" for x in values])+" |")
    lines += ["","## Lead descriptive contrast", "",
              "Selective curvature minus waiting on the same gate, in percent of waiting cost, "
              "for the two refitted policies on ordinary starts. Positive is more expensive.", ""]
    for r in contrasts:
        if (r["split"],r["cell"],r["method"],r["reference"])==("test",r["source"],"Selective","Wait"):
            effect = "undefined" if r["pct"] is None else f"{r['pct']:+.3f}%"
            interval = "unavailable" if r["lower"] is None else f"{r['lower']:+.3f}% to {r['upper']:+.3f}%"
            lines.append(f"- {r['cell']} estimated change {effect}, paired percentile interval {interval}.")
    lines += ["", "## Evidence limits", "",
              f"Of {len(contrasts)} matched comparisons, {sum(r['identical_outcomes'] for r in contrasts)} "
              "had exactly the same recorded per-attempt costs and solves. "
              f"{sum(r['undefined']>0 for r in contrasts)} had at least one undefined resample. "
              "No interval is reported in either case. Other intervals are descriptive paired bootstrap "
              "percentiles conditional on trained policies. No multiplicity correction or selection of a winning "
              "policy is applied. Disagreement with the earlier image study cannot overturn its fixed test.", "",
              "[Design](../../PROTOCOL.md) · [All methods](summary.csv) · [Paired contrasts](contrasts.csv) · "
              "[Gate decomposition](routing.csv) · [Actions](actions.csv) · [Starts](raw.jsonl)"]
    return ("\n".join(lines)+"\n").encode()


def tables(folder, fitted, data, rates):
    summary,routing,actions,contrasts = [],[],[],[]
    for idx,((cell,split),rows) in enumerate(sorted(data.items())):
        n=len(rows)
        weights=np.random.default_rng(73160+idx).multinomial(n,[1/n]*n,size=4000)
        for src in sources(cell):
            groups=matched(fitted[src],rows)
            scores,details=evaluate(fitted[src],rows,transfer=src!=cell)
            scores.extend(controls(scores,rates[src]))
            for r in scores:
                name=r["method"]
                secondary=None
                if name in groups:
                    sample=groups[name]
                    if any(a["seed"]!=b["seed"] for a,b in zip(sample,rows,strict=True)):
                        raise ValueError("Start mismatch")
                    if any(sum(a[k] for a in sample)!=r[key]
                           for k,key in (("success","solves"),("bought","bought"),("cost","spend"))):
                        raise ValueError("Decision accounting mismatch")
                    held=[b["secondary"] for a,b in zip(sample,rows) if a["success"]]
                    secondary=sum(held)/len(held) if held else None
                    actions.extend(sample)
                summary.append(dict(r,split=split,secondary_on_solves=secondary))
            routing.extend(dict(r,split=split) for r in details)
            for m,ref in PAIRS:
                contrasts.append(dict(cell=cell,source=src,split=split,method=m,reference=ref,
                                      **paired_interval(groups[m],groups[ref],weights)))
    if tuple(map(len,(summary,routing,actions,contrasts)))!=(168,36,15360,84):
        raise ValueError("Unexpected number of rows")
    for name, rows in zip(DERIVED,(summary,routing,actions,contrasts)):
        image.save_rows(folder/name,rows)
    image.put(folder/"REPORT.md",describe(summary,contrasts))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("develop","verify","evaluate","replay"))
    stage=cli.parse_args().stage
    torch.set_num_threads(1)
    if stage=="develop":
        if OUT.exists() and any(OUT.iterdir()):
            raise ValueError("Use a fresh study folder")
        image.save_records(OUT,"development",collect(FIT))
        image.put(OUT/"lock.json",manifest(OUT,models(load(OUT/"development.jsonl",FIT))))
    else:
        fitted=verify(OUT)
        rates={k:v["rate"] for k,v in json.loads((OUT/"lock.json").read_bytes())["choices"].items()}
        if stage=="evaluate":
            if {x.name for x in OUT.iterdir()}!={"lock.json","development.jsonl"}:
                raise ValueError("Unrecognized starting state")
            image.save_records(OUT,"raw",collect(TEST))
            tables(OUT,fitted,load(OUT/"raw.jsonl",TEST),rates)
        elif stage=="replay":
            with TemporaryDirectory() as td:
                tables(Path(td),fitted,load(OUT/"raw.jsonl",TEST),rates)
                for key in DERIVED:
                    if (OUT/key).read_bytes()!=(Path(td)/key).read_bytes():
                        raise ValueError("Replay differs in "+key)
    print("Verified frontiers "+stage)


if __name__=="__main__":
    main()
