"""Post hoc bound on the scope left by exact first-hit-preserving grid compression."""

import argparse
import json
from fractions import Fraction
from pathlib import Path


def opportunity(rows, grid, target, f, m):
    ends = []
    for row in rows:
        hit = next(
            (x["step"] for x in row["checks"] if x["step"] in grid and x["count"] >= target), None
        )
        ends.append(hit)
    must = set(ends) - {None}
    S = sum(v is not None for v in ends)
    if not S:
        return None
    L = U = dense = 0
    for row, hit in zip(rows, ends, strict=True):
        for x in row["checks"]:
            U += x["update_ns"]
            L += x["step"] in must
            dense += x["step"] in grid
            if hit == x["step"]:
                break
    W = U + L * f
    return (
        S,
        L,
        dense,
        sorted(must),
        U,
        100 * (W - U - S * m) / W,
        100 * (dense * f - S * m) / (U + dense * f),
    )


def analyze(folder):
    rows = [json.loads(s) for s in (folder / "attempts.jsonl").read_text().splitlines()]
    grid = tuple(range(300, 1201, 100))
    if len(rows) != 3 or any(tuple(x["step"] for x in r["checks"]) != grid for r in rows):
        raise ValueError("Needs the complete three paths")
    prices = {
        tag: Fraction(
            sum(p["ns"] for r in rows for x in r["checks"] for p in x["paths"] if p["mode"] == tag),
            30,
        )
        for tag in ("direct", "eager_complete", "deferred_complete")
    }
    f = prices["direct"]
    m = min(prices.values())
    if not 0 < m <= f:
        raise ValueError("Invalid prices")
    print("""# How much of the opportunity is just check timing?

This diagnostic was designed **after** seeing the three CIFAR-10 development paths. It cannot rescue the failed 55% gate. We retain that decision. Here we deliberately grant both methods information from all the paths, including future checks, to separate the opportunity due to scheduling from the cost of verifying first hits.

For a given target and grid, fix the first observed hit of every start, including failures through the horizon. A common subset of full checks must contain the union of those hit times to reproduce the exact stopping vector. This union also suffices. Removing all other checks cannot introduce an earlier hit. Under positive additive check prices it is therefore the cheapest full schedule with that stopping vector, up to unused steps after all stops. For zero hits the ratio is undefined.

Let U denote observed training cost through those endpoints, S hits and L the checks charged by the union schedule, counting failed starts. Let F be the mean direct price and m the cheapest mean completed path including direct. Grant the screen every failed check for free, even if it uses side information or multiple looks. It still pays U and at least Sm to verify the hits. The upper bound on percentage savings against the compressed control is

$$
100\\frac{LF-Sm}{U+LF}.
$$

This diagnostic also gives an expected time per hit ceiling after misses if U remains a cost floor, detections cannot increase, and confirmations still cost at least m. Inspecting all integer targets requires no threshold tuning. The first-hit vectors are constant between adjacent observed counts. We enumerate every target in each such interval by its upper endpoint.

| Grid | Targets with hits | Max vs original | Original interval | Original hits | Max vs compressed | Compressed interval | Compressed hits | Scheduled steps | Checks charged |
|---|---:|---:|---|---:|---:|---|---:|---|---:|""")
    for name, steps in (("Dense", grid), ("Sparse", grid[1::2])):
        breaks = sorted(
            {0, 6000} | {x["count"] for r in rows for x in r["checks"] if x["step"] in steps}
        )
        cases = []
        for a, b in zip(breaks, breaks[1:]):
            z = opportunity(rows, steps, b, f, m)
            if z:
                cases.append((a + 1, b, z))
        lo, hi, v = max(cases, key=lambda z: z[2][5])
        start, end, full = max(cases, key=lambda z: z[2][6])
        print(
            f"| {name} | 1–{cases[-1][1]} | {float(full[6]):.3f}% | {start}–{end} | {full[0]}/3 | {float(v[5]):.3f}% | {lo}–{hi} | {v[0]}/3 | {', '.join(map(str, v[3]))} | {v[1]} |"
        )
    print(f"""
The comparison uses F = {float(f / 1e6):.3f} ms and m = {float(m / 1e6):.3f} ms. For each column the maximum can occur at a different target. These are ceilings conditional on three paths, unchanged training intervals and supplied price floors. The compressed comparator cannot be chosen this way before training. It can overfit severely with only three starts. A deployment test must learn the full schedule on separate starts and then keep it fixed. This exercise characterizes retrospective opportunity only. It selects no new target or method.""")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    analyze(p.parse_args().folder)
