"""Retrospective fixed-path accounting. Run from repository root, no model or dataset."""

import hashlib
import json
from functools import cache
from itertools import islice
from math import comb as binomial
from pathlib import Path

comb = cache(binomial)
N = 8000
GRID = {"cifar10": (2400, 60, 70), "cifar100": (640, 90, 150)}
SHA = "4b57e064bf09a7a063cf0f6c437bc2fa9face30408f908b797c669b70dde921b"


LOOKS = tuple(range(512, 4097, 512))


@cache
def paths(take, target):
    """Count permitted prefixes by hit count. Two-stage counts exclude earlier exits."""
    if take != 0:
        terms = [1]
        for k in range(min(take, target)):
            terms.append(terms[-1] * (take - k) // (k + 1))
        return terms
    first = cutoff(target, 1024, 200)
    last = cutoff(target, 3072, 100) + 1
    a, b = paths(1024, target), paths(2048, target)
    return [sum(a[j] * b[k - j] for j in range(first + 1, k + 1)) for k in range(last + 1)]


def masses(hits, target, take):
    """Integer path counts. A zero take denotes the second stage at 3072."""
    remaining = N - (take or 3072)
    if hits > remaining:
        raise ValueError("Recurrence needs at least as many incorrect examples as draws.")
    suffix = comb(remaining, hits)
    for k, prefix in enumerate(paths(take, target)):
        yield prefix * suffix
        suffix = suffix * (hits - k) // (remaining - hits + k + 1)


@cache
def cutoff(target, take, scale=100):
    budget = comb(N, target) // scale
    if not take:
        budget -= rejected(target, target, 1024, 200)
    for k, count in enumerate(masses(target, target, take)):
        budget -= count
        if budget < 0:
            return k - 1
    raise ValueError("Cutoff outside supported range.")


@cache
def rejected(hits, target, take, scale=100):
    upto = cutoff(target, take, scale)
    return sum(islice(masses(hits, target, take), upto + 1))


def estimate(checks, target, take, wall):
    exits = credit = misses = 0
    stages = [(take, 100)] if take else [(1024, 200), (0, 100)]
    for z in checks:
        hits = z["count"]
        den = comb(N, hits)
        for t, scale in stages:
            prob = rejected(hits, target, t, scale) / den
            if hits < target:
                exits += prob
                credit += prob * z["ns"] * (N - (t or 3072)) / N
            else:
                misses += prob
    return 100 * credit / wall, exits, misses, (credit - 0.05 * wall) / (16 * 1e6)


def main():
    raw = Path("trial/results/attempts.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Expected the released trial receipts.")
    rows = [json.loads(line) for line in raw.splitlines()]
    print(
        "| Cell | Hits | Checks | Wall / validation (s) | "
        + " | ".join(map(str, LOOKS))
        + " | 1024+3072 | 2560 exits | 2560 misses | 2560 margin (ms/start) |"
    )
    print("|---|" + "---:|" * 15)
    for task, (target, plain, residual) in GRID.items():
        for model, start in (("plain", plain), ("residual", residual)):
            arms = [r for r in rows if (r["task"], r["model"], r["arm"]) == (task, model, "tail")]
            if len({r["seed"] for r in arms}) != len(arms) or len(arms) != 16:
                raise ValueError("Expected all 16 starts.")
            for r in arms:
                seq = r["checks"]
                if [z["step"] for z in seq] != list(range(start, r["stop"] + 1, 10)):
                    raise ValueError("Wrong grid.")
                for i, z in enumerate(seq):
                    if z["images"] != N or int(z["bits"], 16).bit_count() != z["count"]:
                        raise ValueError("Incomplete validation.")
                    if (z["count"] >= target) != (i == len(seq) - 1 and r["solved"]):
                        raise ValueError("Inconsistent hit.")
            checks = [z for r in arms for z in r["checks"]]
            wall = sum(r["wall_ns"] for r in arms)
            validation = sum(z["ns"] for z in checks)
            hits = sum(r["solved"] for r in arms)
            costs = {t: estimate(checks, target, t, wall) for t in (*LOOKS, 0)}
            fields = [f"{v[0]:.2f}%" for v in costs.values()]
            _, exits, misses, margin = costs[2560]
            fields.extend([f"{exits:.2f}", f"{misses:.4f}", f"{margin:+.1f}"])
            print(
                f"| CIFAR-{task[5:]} {model} | {hits} | {len(checks)} | "
                f"{wall / 1e9:.3f} / {validation / 1e9:.3f} | " + " | ".join(fields) + " |"
            )


if __name__ == "__main__":
    main()
