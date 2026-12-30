"""Descriptive replay of prospective schedules on previously disclosed study records."""

import argparse
import json
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

ALPHA = Q(1, 100)
METHODS = ("blind", "singleton", "ordered-unseen", "ordered-all")


def omissions(hist, method, alpha=ALPHA):
    """Counts on the finite grid only. Guaranteed among starts with a hit."""
    if method not in METHODS or any(type(x) != int or x < 0 for x in hist) or not 0 <= alpha <= 1:
        raise ValueError("Invalid method or calibration")
    budget = alpha * (sum(hist) + 1)
    if method == "blind":
        return [alpha] * len(hist)
    if method == "singleton":
        coin = min(Q(1), budget / (1 + hist.count(1)))
        return [Q(0) if x else coin for x in hist]
    unseen = method == "ordered-unseen"
    p = []
    # Under a uniform working law with unit costs, earlier checks have greater
    # potential for saving work per missed hit. Apply the same order to each H.
    used = 0
    for x in hist:
        p.append(Q(0) if unseen and x else min(Q(1), max(Q(0), budget - used) / (x + 1)))
        if not unseen or x == 1:
            used += x
    return p


def data(root, source, task, arch, grid, arm, n):
    records = (root / source / "results/attempts.jsonl").read_text().splitlines()
    out = {}
    target = {"noisy100": 486, "tiny200": 117}[task]
    for line in records:
        r = json.loads(line)
        if (r["model"], r["task"], r["arm"]) != (arch, task, arm):
            continue
        checks = r["checks"]
        steps = [x["step"] for x in checks]
        j = len(steps) - 1 if r["solved"] else len(grid)
        if (
            not steps
            or steps != grid[: j + 1]
            or steps[-1] != r["stop"]
            or r["seed"] in out
            or any(
                x["images"] != 6000 or (x["count"] >= target) != (i == j)
                for i, x in enumerate(checks)
            )
        ):
            raise ValueError("Noncontiguous control or uncovered first hit")
        out[r["seed"]] = j
    if len(out) != n:
        raise ValueError("Bad arm size")
    return out


def score(labels, p):
    """Expected counts under shared coins or independent coins, with NO recovery."""
    d = len(p)
    lost = avoided = shared = independent = 0
    for y in labels:
        avoided += sum(p[:y])
        shared += sum(1 - v for v in p[: min(y + 1, d)])
        independent += sum(1 - v for v in p[: min(y + 1, d)])
        if y < d:
            lost += p[y]
            shared += sum(max(Q(0), p[y] - v) for v in p[y + 1 :])
            independent += sum(p[y] * (1 - v) for v in p[y + 1 :])
    hits = sum(y < d for y in labels)
    failed = sum(labels)
    if not 0 <= lost < hits or not failed or shared > independent:
        raise ValueError("Invalid endpoint")
    return (
        100 * avoided / failed,
        100 * lost / hits,
        100 * (1 - shared * hits / ((failed + hits) * (hits - lost))),
        100 * (1 - independent * hits / ((failed + hits) * (hits - lost))),
    )


def report(root):
    print("""# Can a schedule predicted from previous hits actually help?

**Exploratory, after the earlier outcomes were public.** We fit schedules using full reference arms in the [adaptive study](../readcost/results/REPORT.md) and inspect their consequences on the [packed plain](../plaincheck/results/REPORT.md) and [residual full](../replicate/results/REPORT.md) records. No new runs or GPU clock claims. The protocols, targets and late grids stay fixed. There are 24 earlier starts per plain task, eight per residual task, and 36 later starts per cell. No seed appears on both sides. Only reference first hits and censoring at the horizon enter this calculation.

The [rule](GRID.md) is designed for at most 1% probability of omitting a first hit **among starts that would have one**, averaged over exchangeable calibration and test starts. A single realized split can exceed 1%. Exchangeability between earlier and later sessions is unproven, particularly across implementations. Prices are one unit per full check. Blind skips each time with marginal probability 1%. Singleton occasionally omits unseen times using randomized frequency ties. Ordered rules allocate the augmented histogram budget to earlier steps first, using a uniform working prior over hit times and failure. Ordered-unseen protects every observed time. Ordered-all does not.

| Task | Network | Rule | Failed checks avoided | First hits missed | Net, shared | Net, independent |
|---|---|---|---:|---:|---:|---:|""")
    allseeds = set()
    for task, left in (("noisy100", 140), ("tiny200", 100)):
        grid = list(range(left, 241, 10))
        for arch in ("plain", "residual"):
            plain = arch == "plain"
            fit = data(root, "readcost", task, arch, grid, "full", 24 if plain else 8)
            ev = data(
                root,
                "plaincheck" if plain else "replicate",
                task,
                arch,
                grid,
                "packed" if plain else "full",
                36,
            )
            if fit.keys() & ev.keys() or allseeds & (fit.keys() | ev.keys()):
                raise ValueError("Split overlap")
            allseeds.update(fit.keys() | ev.keys())
            counts = Counter(fit.values())
            hist = tuple(counts[i] for i in range(len(grid)))
            for rule in METHODS:
                values = score(list(ev.values()), omissions(hist, rule))
                print(
                    f"| {task} | {arch} | {rule} | "
                    + " | ".join(f"{float(z):.3f}%" for z in values)
                    + " |"
                )
    print("""
The first two percentages divide expected avoided failures and expected lost hits by their respective reference totals. The two net columns compare **expected full checks per verified hit** with the control, including entire unsuccessful starts. Positive percentages favor skipping. A single shared uniform coin can cancel future checks together when the first hit was skipped. Independent coins preserve the same marginals. Blind with a shared coin occasionally skips every check and loses entire starts.

If the first hit is missed we charge every later scheduled check through the horizon and assume no later hit. This is worst-case recovery given the observed hit time. It is deliberately unfavorable for detection. No features, initial training, continuation updates, calibration or policy overhead enter these unit prices. Even a positive number in the net columns cannot establish a reduction in actual training time. The risk here is across new starts and has a different interpretation from a fresh random image prefix at a fixed checkpoint.""")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    report(p.parse_args().root)
