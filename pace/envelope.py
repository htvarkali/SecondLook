"""Subset counts for fitting and post-release price sensitivity on full paths."""
import csv
from fractions import Fraction
import io

import numpy as np

GRID = tuple(range(0, 81, 5))
FULL = (1 << 15)-1
PRICES = ("0.05", "0.25", "1", "4", "16")
N = 192


def _mask(steps):
    if (not steps or any(type(t) is not int or t not in GRID for t in steps)
            or list(steps) != sorted(set(steps)) or steps[0] != 0 or steps[-1] != 80):
        raise ValueError("Expected a fixed schedule with both endpoints")
    return sum(1 << (t//5-1) for t in steps[1:-1])


def _subsets(counts):
    """At index x count paths whose set of optional crossings is a subset of x."""
    result = counts.copy()
    for bit in range(15):
        stride = 1 << bit
        view = result.reshape(-1, 2*stride)
        view[:, stride:] += view[:, :stride]
    return result


def schedule_totals(rows):
    """Exact aggregate work, observed solves and disagreements for every mask."""
    not_initial = np.zeros(FULL+1, dtype=np.int64)
    no_endpoint = np.zeros_like(not_initial)
    first = np.zeros_like(not_initial)
    for r in rows:
        points = r["checks"]
        target = r["target"]
        if (type(target) is not int or not 0 < target <= 520 or r["steps"] != 80
                or tuple(t for t,_ in points) != GRID
                or any(type(t) is not int or type(n) is not int or not 0 <= n <= 520
                       for t,n in points)):
            raise ValueError("Expected a complete dense shadow path")
        hits = [t for t,n in points if n >= target]
        if r["hit"] != (hits[0] if hits else None):
            raise ValueError("Changed dense first hit")
        if hits and hits[0] == 0:
            continue
        bits = sum(1 << (t//5-1) for t in hits if t < 80)
        not_initial[bits] += 1
        no_endpoint[bits] += int(not hits or hits[-1] < 80)
        if bits:
            first[bits & -bits] += 1

    schedules = np.arange(FULL+1)
    # A run is live before t exactly when it missed at zero and none of its
    # optional hits intersect the checks already requested by that mask.
    subsets = _subsets(not_initial)
    updates = np.zeros_like(not_initial)
    checks = np.full_like(not_initial, len(rows))
    for j in range(16):
        previous = schedules & ((1 << j)-1)
        alive = subsets[FULL ^ previous]
        updates += 5*alive
        checks += alive if j == 15 else alive*((schedules & (1 << j)) != 0)
    solves = len(rows)-_subsets(no_endpoint)[FULL ^ schedules]
    # The first hit differs iff the schedule omitted that very grid point.
    errors = _subsets(first)[FULL ^ schedules]
    if not np.all((solves <= solves[FULL]) & (solves[FULL]-solves <= errors)):
        raise ArithmeticError("Inconsistent shadow outcomes")
    return list(zip(updates.tolist(), checks.tolist(), solves.tolist(), errors.tolist()))


def _price(task, totals, frozen, label, price):
    """Exact rational comparisons, including ties on constrained frontiers."""
    dense = totals[FULL][2]
    costs = [u*price.denominator+c*price.numerator for u,c,_,_ in totals]
    # One minimum per error count suffices to check dominance. Traverse masks
    # in ascending order to keep the smallest integer for every cost tie.
    groups = {}
    for i, (_,_,solves,errors) in enumerate(totals):
        if solves:
            prev = groups.get(errors)
            if prev is None or costs[i]*totals[prev][2] < costs[prev]*solves:
                groups[errors] = i

    def ratio(i):
        return Fraction(costs[i], totals[i][2]*price.denominator) if totals[i][2] else None

    def best(indices):
        return min(indices, key=lambda i:(ratio(i),i), default=None)

    allowed = {e:ratio(i) for e,i in groups.items() if e*20 <= dense}
    optimum = best(groups.values())
    constrained = best(groups[e] for e in allowed)
    schedules = dict(frozen, Oracle=optimum, Constrained=constrained)
    rows = []
    for name,i in schedules.items():
        # No Dense solves means no finite solution to either optimization.
        row = dict(task=task, price=label, price_num=price.numerator, price_den=price.denominator,
                   arm=name, mask=i, dense_hits=dense)
        if i is not None:
            updates,checks,solves,errors = totals[i]
            cost = ratio(i)
            feasible = cost is not None and 20*errors <= dense
            frontier = feasible and not any(
                e <= errors and value <= cost and (e < errors or value < cost)
                for e,value in allowed.items())
            row.update(updates=updates, checks=checks, hits=solves,
                       missed=dense-solves, delayed=errors-(dense-solves), disagreements=errors,
                       disagreement_pct=100*errors/dense if dense else None,
                       units_per_hit=float(cost) if cost is not None else None,
                       regret_pct=float(100*(cost/ratio(optimum)-1)) if cost is not None else None,
                       feasible=feasible, frontier=frontier,
                       constrained_best=feasible and cost==ratio(constrained),
                       constrained_regret_pct=float(100*(cost/ratio(constrained)-1)) if feasible else None)
        rows.append(row)
    return rows


def _summary(rows):
    lines = [
        "Does at least one of Tail and Dense attain the exact constrained minimum at each "
        "task's development price? A strict gap to both feasible simple schedules, or to Dense "
        "when Tail is infeasible, refutes this on that task. Ties count. Other prices are sensitivity checks.",
        "",
        "| Task | Check price | Best mask | Constrained mask | Tail on frontier | Dense on frontier | Simple optimum |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for group in rows:
        by = {r["arm"]:r for r in group}
        simple = [m for m in ("Tail","Dense") if by[m]["constrained_best"]]
        if by["Constrained"]["mask"] is None:
            outcome = "undefined"
        else:
            outcome = ", ".join(simple) or "neither"
        def state(name):
            r = by[name]
            return ("yes" if r["frontier"] else "no") if r["feasible"] else "infeasible"
        price = by["Dense"]["price"]
        if price == "development":
            price += f" ({by['Dense']['price_num'] / by['Dense']['price_den']:.4g})"
        def show(name):
            value = by[name]["mask"]
            return "—" if value is None else str(value)
        lines.append(f"| {by['Dense']['task']} | {price} | {show('Oracle')} | {show('Constrained')} | "
                     f"{state('Tail')} | {state('Dense')} | {outcome} |")
    lines.extend([
        "",
        "Each task uses the same 192 released full paths at the frozen rate. All 32,768 static schedules "
        "check at zero and, if still running, 80. Bit zero selects step 5, bit 14 step 75. Ties display "
        "the smallest mask. End, Tail, Dense, BestMask, Robust and Repaired stay frozen at every price.",
        "",
        "Cost is total updates plus the stated price times visited checks, divided by observed hits. "
        "Failures pay through step 80. Development price is the locked check/update ratio. "
        "Other prices are hypothetical. A miss in the [CSV](probe.csv) is a transient Dense success "
        "lost entirely. A delayed success still solves. Both count toward disagreement among Dense hits.",
        "",
        "The constrained minimum permits at most 5% disagreement. Frontier means feasible with no mask "
        "weakly improving cost and disagreements and strictly improving one. Regret is percent excess "
        "cost over the unrestricted or constrained minimum. Infeasible constrained comparisons and "
        "zero-hit costs are blank.",
        "",
        "The minima use hindsight on these same starts. They quantify model headroom only. They do not "
        "select a deployable schedule, measure elapsed time, enforce secondary accuracy, establish "
        "causality or provide a future error guarantee. Adaptive schedules are outside this family.",
    ])
    return lines


def produce(records, lock, number):
    """Return deterministic report bytes. The caller handles approved file I/O."""
    specs = lock["tasks"]
    if type(number) is not int or number < 1 or not specs:
        raise ValueError("Invalid monitoring request")
    grouped = {task:[] for task in specs}
    for r in records:
        if r["task"] not in grouped:
            raise ValueError("Unexpected monitoring task")
        grouped[r["task"]].append(r)
    summaries = []
    for task, rows in sorted(grouped.items()):
        spec = specs[task]
        if (len(rows)!=N or len({r["seed"] for r in rows})!=N or len({r["target"] for r in rows})!=1
                or any(type(spec[k]) is not int or spec[k] <= 0 for k in ("check_ns","update_ns"))):
            raise ValueError("Invalid task, seed set or locked price")
        frozen = {"BestMask":_mask(spec["best"]), "Repaired":_mask(spec["repaired"]),
                  "Robust":_mask(spec["robust"]), "Tail":_mask(spec["tail"]), "Dense":FULL, "End":0}
        totals = schedule_totals(rows)
        for label in (*PRICES,"development"):
            price = (Fraction(spec["check_ns"], spec["update_ns"])
                     if label == "development" else Fraction(label))
            summaries.append(_price(task,totals,frozen,label,price))
    out = io.StringIO()
    writer = csv.DictWriter(out,fieldnames=list(summaries[0][0]),lineterminator="\n")
    writer.writeheader()
    for group in summaries:
        writer.writerows(group)
    lines = [f"# Probe {number} · Static monitoring prices", "", *_summary(summaries), ""]
    return {"probe.csv":out.getvalue().encode(), "NOTE.md":"\n".join(lines).encode()}
