"""Generate every registered comparison without selecting outcomes."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
ORDER = ("full","late","uniform","votes","union","bet","single","margin","legacy","python_uniform")


def num(x):
    return "undefined" if x is None else f"{x:.2f}".replace("-","−")


def row(*x):
    return "| "+" | ".join(str(v) for v in x)+" |"


def table(header,rows):
    return "\n".join([row(*header),row("---",*(["---:"]*(len(header)-1))),*rows])


def title(key):
    return key.replace("_"," ").title()


def ci(c):
    return "["+", ".join(map(num,c["ci975"]))+"]"


def status(ok):
    return "passed" if ok else "failed"


def report(summary):
    text = ["# A deployment that keeps its decision tables",
            "The [transfer protocol](PROTOCOL.md) locked the policies and the changed criteria before this study. "
            "Earlier outcomes were known. Every strategy started with a separate empty store for each task. "
            "Only numerical thresholds carried over between campaigns. There were 320 distinct starts with ten "
            "arms per start, or 3,200 timed attempts on a shared M1 CPU.",
            "The first 23,136 and last 12,288 elements of a new permutation of each earlier training pool served "
            "as training and validation examples. None of the validation items were in the earlier campaign panels. "
            "These items could have trained earlier development models. Both the training and validation sets changed, "
            "so an across-study difference cannot be attributed solely to caching.",
            "The Margin versus Full and Uniform criterion **"+status(summary["method_both"])+"** across the two tasks. "
            "The criterion against every alternative strategy **"+status(summary["strongest_both"])+"**. "
            "This study requires exact first hits from Margin and Uniform. The earlier test also required agreement "
            "from every common-grid strategy and remains a failed test. Both equivalence checks together "
            +status(summary["equivalent_both"])+".",
            f"The audit checked {summary['table_requests']:,} requests, {summary['table_misses']:,} builds "
            f"and {summary['table_hits']:,} hits. There were {summary['distinct_tables']:,} distinct keys and "
            f"{summary['entries']:,} distinct-key entries. Counting separate copies per arm gives "
            f"{summary['table_entries']:,} resident integer entries, excluding allocator and object overhead. "
            "Legacy duplicates Margin using Python integers. Python Uniform does this for Uniform. Other screens "
            "use certified intervals with exact fallback. Full and Late require no tables."]
    for task,label in (("fashion","Fashion-MNIST"),("kmnist","KMNIST")):
        d = summary["tasks"][task]
        arms = d["arms"]
        text += ["## "+label,
                 "Primary criterion "+status(d["method"])+". Strongest-control criterion "+status(d["strongest"])+". "
                 "Cold covers eight attempts per arm and warm covers 152. First counts exact original first hits. "
                 "Strict ms charges all attempts but credits only first hits. Bit Δ counts discrepancies with Full.",
                 table(["Strategy","Hits","First","Delayed","Lost","Bit Δ","False rejects","All ms/hit","Cold","Warm","Strict ms"],
                       [row(title(k),v["verified"],v["strict"],v["delayed"],v["lost"],v["disagreements"],v["false_rejects"],
                            num(v["ms_per_hit"]),num(v["cold_ms_per_hit"]),num(v["warm_ms_per_hit"]),num(v["strict_ms"]))
                        for k in ORDER for v in [arms[k]]]),
                 "### Paired savings (%)",
                 "Each row compares Margin with the named alternative, except for the last row comparing accelerated "
                 "Uniform against Python Uniform. Positive favors the first method. All includes cold and warm. "
                 "The 97.5% percentile intervals apply only to the warm estimate, using 20,000 resamples of 19 paired campaigns. "
                 "B1 and B2 show consecutive ten-campaign blocks. Omitted counts undefined eventual and strict resamples. "
                 "Intervals condition on the realized start-up, panel and machine. Variable keys can leave residual dependence.",
                 table(["Versus","All","Warm","Warm interval","B1","B2","Strict all","Strict warm","Strict interval","Omitted"],
                      [row(n,num(v["percent"]),num(v["warm_percent"]),ci(v),*map(num,v["halves"]),
                           num(v["strict"]["percent"]),num(v["strict"]["warm_percent"]),ci(v["strict"]),
                           str(v["undefined"])+" / "+str(v["strict"]["undefined"]))
                       for n,v in [(title(k),d["primary_vs"][k]) for k in ORDER if k!="margin"]+
                                  [("Uniform vs Python Uniform",d["uniform_vs_python"])]]),
                 "### Reuse and costs",
                 "Costs are milliseconds per verified hit over all twenty campaigns. Packing includes store setup "
                 "and table construction. A variable Union group can force new tables. Bet uses the initial uniform tables.",
                 table(["Strategy","Cold builds","Later builds","Hits on keys","Entries","Model","Training","Validation","Pack","Extract","Rank","Repack"],
                   [row(title(k),v["cold_table_misses"],v["warm_table_misses"],v["table_hits"],v["table_entries"],
                        *(num(v["ms_components"][j]) for j in
                        ("setup","training","validation","packing","extraction","sorting","repack")))
                    for k in ORDER for v in [arms[k]]])]
    text += ["## Verification",
             "This [design](https://github.com/htvarkali/SecondLook/commit/4b458bc732f5eb7f6ab361d1c2a9ba937e9b09f9) preceded the [session](results/session.json). "
             "The [inventory](results/complete.json) binds 400 campaign records and the session. The [analysis](analysis.py) "
             "recomputes the [summary](summary.json) from clocks, predictions, cached margins, cutoff requests and decisions. "
             "The [guide](../cache/README.md) includes reproduction commands. As in previous campaigns, common input loading, "
             "offline model selection, compilation and audit serialization are outside the repeated training metric. "
             "These estimates do not characterize a standalone single run, an unseen data source or another device."]
    return "\n\n".join(text)+"\n"


if __name__=="__main__":
    print(report(json.loads((HERE/"summary.json").read_bytes())),end="")
