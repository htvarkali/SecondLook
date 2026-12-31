"""Generate the full timing report from the audited summary. No fitting or training."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ("full","uniform","votes","union","bet","single","margin","legacy",
         "late","late_uniform","late_single","late_margin")
GATES = dict(systems="Equivalent implementation versus Legacy", method="Method versus Full and Uniform",
             strongest="Method versus every competing strategy", later="Late Margin versus three delayed controls")


def name(arm):
    return arm.replace("_"," ").title()


def f(x):
    return "undefined" if x is None else f"{x:.2f}".replace("-","−")


def interval(ci):
    return "["+", ".join(map(f,ci))+"]"


def row(*values):
    return "| "+" | ".join(map(str,values))+" |"


def table(header, rows):
    return "\n".join([row(*header),row("---",*(["---:"]*(len(header)-1))),*rows])


def report(data):
    tasks = data["tasks"]
    text = ["# Same validation decisions, different setup costs",
            "We timed 24 paired campaigns of eight starts per strategy on each of two fixed panels. "
            "There were 384 fresh initializations and 4,608 timed attempts. "
            "All twelve arms used the same seed and batch stream within each matched start. "
            "This [new design](PROTOCOL.md) transferred the [previous policies](../cache/development/freeze.json) "
            "without refitting. The earlier results were known. Repeated attempts share data and hardware.",
            table(["Prespecified test","Fashion","KMNIST","Both"],
                  [row(label,*["Pass" if outcome else "Fail" for outcome in
                    (tasks["fashion"][k],tasks["kmnist"][k],data[k+"_both"])]) for k,label in GATES.items()]),
            "Legacy uses the original arbitrary-precision arithmetic for Margin. All other hypergeometric screens use "
            "the [bounded integer implementation](CUTOFF.md) with exact fallback. Full and Late have no tables. "
            "No arm gets free tables. Preparation includes permutation, physical packing and boundary computation. "
            "Training includes both initial starts, even if they supply no usable rankings. "
            "The process held the data in memory. Common input loading, software compilation (0.30 s), library loading, "
            "offline development and audit logging are outside campaign time. The training metric is a sum of charged "
            "clock intervals divided by verified hits, including failed starts. "
            "The [earlier study](../cache/REPORT.md) reports development costs separately.",
            f"The native audit compared {data['entries']:,} entries across {data['distinct_tables']} distinct tables "
            "with arbitrary-precision Python. "
            + ("All matched. Accelerated Margin and Legacy had identical cached scores, stop decisions, "
               "observed predictions, chunks and hits throughout." if data["equivalent_both"] else
               "At least one recorded policy transcript differed. The equivalence claim fails."),
            "The method test requires at least 144 Full successes, identical overlapping predictions and first hits "
            "across all common-grid strategies, and at least 3% estimated savings with positive lower interval limits "
            "against both main controls. The strongest test adds every remaining strategy, including the delayed ones. "
            "The systems test instead compares identical decisions with different table implementations. "
            "The later-grid test compares Late Margin to all three other late strategies with later-grid agreement. "
            "None of the late strategies protects checkpoints before its start."]
    for task,title in (("fashion","Fashion-MNIST"),("kmnist","KMNIST")):
        result = tasks[task]
        arms = result["arms"]
        text += ["## "+title,
                 "Each row has 192 attempts. First counts the exact first qualifying checkpoint on the original grid. "
                 "Strict ms charges every attempt but credits only those first hits. Late Δ counts differences from "
                 "exhaustive validation on the later grid for the four delayed strategies. Bit Δ counts disagreements "
                 "on observed items. False rejects count passing checkpoints discarded by a screen.",
                 table(["Strategy","Hits","First","Delayed","Lost","Late Δ","Bit Δ","False rejects","ms/hit","Strict ms"],
                       [row(name(k),v["verified"],v["strict"],v["delayed"],v["lost"],
                            v["late_grid_changes"] if k.startswith("late") else "–",v["disagreements"],
                            v["false_rejects"],f(v["ms_per_hit"]),f(v["strict_ms"])) for k in ORDER for v in [arms[k]]]),
                 "### Paired savings in percent",
                 "Positive values favor the named primary method. Each contrast uses the ratio of total times per "
                 "verified hit. Intervals use 20,000 paired resamples of 24 campaigns. B1 and B2 use twelve campaigns each. "
                 "Omitted counts undefined resamples for eventual and strict comparisons, respectively. "
                 "Intervals are conditional on these panels and this machine, with no familywise correction across arms."]
        for key,target in (("primary_vs","Margin"),("late_margin_vs","Late Margin")):
            results = result[key]
            text.append(table([target+" vs","Saving","97.5% interval","B1","B2","Strict","Strict interval","Omitted"],
                [row(name(k),f(v["percent"]),interval(v["ci975"]),*map(f,v["halves"]),f(v["strict"]["percent"]),
                     interval(v["strict"]["ci975"]),str(v["undefined"])+" / "+str(v["strict"]["undefined"]))
                 for k in ORDER if k in results for v in [results[k]]]))
        text += ["### Where the time went",
                 "All clock columns are milliseconds per verified hit. Initial and second packs include applicable "
                 "tables. Extract and Rank count score recovery and policy specialization. Items counts validation "
                 "examples across all attempted starts per verified hit. Rounding can affect sums.",
                 table(["Strategy","Model setup","Training","Validation","Initial pack","Extract","Rank","Second pack","Items/hit"],
                    [row(name(k),*(f(v["ms_components"][p]) for p in
                         ("setup","training","validation","packing","extraction","sorting","repack")),
                         round(v["items"]/v["verified"]) if v["verified"] else "undefined")
                     for k in ORDER for v in [arms[k]]])]
        def sensitivity(k):
            m,v = arms["margin"], arms[k]
            speed = v["ms_per_hit"]-m["ms_per_hit"]
            def trained(arm):
                comp = arm["ms_components"]
                return comp["training"] + comp["setup"]
            def initial(arm):
                comp = arm["ms_components"]
                return sum(comp[h] for h in ("packing","repack","extraction","sorting"))
            training = trained(v)-trained(m)
            prep = initial(v)-initial(m)
            val = v["ms_components"]["validation"]-m["ms_components"]["validation"]
            return row(name(k),f(speed),f(training),f(prep),f(val),f(prep+val))

        def repay(k, cost):
            # At observed success rates an eight-start campaign earns this much
            # credit at equal expected output, in milliseconds.
            m = arms["margin"]
            delta = arms[k]["ms_per_hit"]-m["ms_per_hit"]
            gain = delta*m["verified"]/24
            return str(math.floor(cost/gain)+1) if gain>0 else "no finite number"
        development = json.loads((HERE.parent/"cache"/"summary.json").read_bytes())["tasks"][task]["development_ms"]
        text += ["### Exploratory cost sensitivity",
                 "Positive entries are milliseconds saved by Margin per verified hit. The last column excludes "
                 "model setup and training. It separates an accounting contribution without rescaling the gate. "
                 "Holding training constant is only a useful counterfactual when the same updates were performed.",
                 table(["Margin vs","Observed","Training and model","Preparation","Validation","Prep plus validation"],
                       [sensitivity(k) for k in ("legacy","full","uniform","single","votes","late")]),
                 "The one-time compiler bill was 300 ms with Apple Clang 21.0.0. At observed mean rates, "
                 +repay("legacy",300)+" eight-start campaigns would cover that cost versus Legacy. "
                 "Against Full, charging the entire multi-policy development bill of "+f(development)+
                 " ms plus compilation to Margin alone gives a break-even count of "+repay("full",300+development)+
                 " campaigns. This stress test deliberately charges Margin for fitting competing methods too. "
                 "It uses equal expected output at the observed yield and ignores uncertainty, future drift "
                 "and any continued maintenance cost. It is an extrapolation, independent of the original timing gate."]
    text += ["## Scope and reproduction",
             "The [design commit](https://github.com/htvarkali/SecondLook/commit/89e7a875c237424773d9d5de92a4b493cee41c12) "
             "preceded the [session](results/session.json). The [manifest](results/complete.json) binds all 576 "
             "campaign records and the [audit](analyze_fast.py) produces the [summary](summary.json). "
             "Run the [reproduction instructions](../cache/README.md) to rebuild this table. "
             "Portable replay can check recorded outcomes without the timed binary. "
             "It cannot attest the identity of that binary. The original library hash is in the session. "
             "Later policies inherited settings chosen on the common grid. The results cannot rank every "
             "possible schedule, and a same-panel retest cannot establish transfer to a new device or data source."]
    return "\n\n".join(text)+"\n"


if __name__=="__main__":
    print(report(json.loads((HERE/"summary.json").read_text())),end="")
