"""Exploratory order diagnostics. No policies are trained, changed or retimed."""
import numpy as np
from audit_scale import ref
from partition import optimize, promote
from replay import audit, development, HERE, load, N, TASKS, GRID, STARTS


def rank(order, bits, k):
    failures = np.flatnonzero(bits[order])
    return int(failures[k-1])+1 if len(failures)>=k else N


def paths(folder, task, k):
    fixed, move, churn = [], [], []
    for i in range(STARTS):
        record = load(folder/f"{task}-{i:02d}.json.gz")
        row = record["rows"]["move"]
        if len(row["checks"]) == 1:
            continue
        margin = np.frombuffer(bytes.fromhex(record["margins"][row["priority"]]), "<f4")
        initial = np.argsort(margin, kind="stable")
        order = initial.copy()
        for step in GRID[1:]:
            bits = ref.bits(record["full"][str(step)])
            fixed.append(rank(initial, bits, k))
            move.append(rank(order, bits, k))
            if int(bits.sum()) < k:
                break
            if step != GRID[1]:
                lost = k-int(bits[order[:k]].sum())
                extra = int(bits.sum())-k
                churn.append((lost, extra))
            order = promote(order, bits[order], k-1)
    return np.array(fixed),np.array(move),churn


def residual_bound(fixed, move, grid):
    # Fixed's optimal partition is feasible for Move and conversely.
    # Bound relative gains by the largest relative reduction of surviving checks.
    frontier = [(int((fixed>t).sum()),int((move>t).sum())) for t in grid]
    return max(100*(1-b/a) for a,b in frontier if a), frontier


def price_saving(fixed, move, prices):
    a, b = [optimize(v,prices)["mean_ns"] for v in (fixed,move)]
    return 100*(1-b/a)


def diagnose(host, task, result, plan):
    k = N-plan["target"]+1
    f,m,changes = paths(HERE/"results"/host,task,k)
    sizes = list(range(1024,N+1,1024))
    bound, frontier = residual_bound(f,m,[0,*sizes[:-1]])
    data = load(HERE/"development"/(task+".json.gz"))
    prices = {int(i):float(np.mean(p)) for i,p in data["prices"]["plain"].items()}
    optimum = price_saving(f,m,prices)
    linear = price_saving(f,m,{i:i for i in sizes})
    if max(linear, optimum) > bound+1e-9:
        raise ValueError("Envelope violated")
    arms = result["arms"]
    delta = {component: arms["fixed"]["ms_components"][component] -
             arms["move"]["ms_components"][component] for component in ("setup","train","check","order")}
    return dict(n=len(f), k=k, mean_fixed=f.mean(), mean_move=m.mean(),
                changes=len(changes), turnover=np.median([x for x,_ in changes]),
                excess=np.median([x for _,x in changes]), bound=bound,
                linear=linear, optimum=optimum, frontier=frontier,
                search=delta["check"]+delta["order"], common=delta["setup"]+delta["train"])


if __name__ == "__main__":
    freeze = development(HERE/"development",False)
    for host in ("local","ci"):
        results = audit(HERE/"results"/host,freeze)
        for task in TASKS:
            row = diagnose(host,task,results[task],freeze["tasks"][task])
            print(host,task)
            print("Still active after 0, 1024, ..., 11264 items (Fixed, Move)",row.pop("frontier"))
            print(" ".join(f"{k}={float(v):.3f}" for k,v in row.items()))
