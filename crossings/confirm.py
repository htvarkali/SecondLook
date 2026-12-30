"""Independent, exploratory all-threshold audit of the recorded CIFAR paths.

Usage: python -B confirm.py path/to/paths.jsonl
The 1,000 cutoffs per panel are correlated descriptions of the same starts.
No refitting or policy selection is involved.
"""

import json
import sys
from collections import Counter
from fractions import Fraction
from itertools import groupby
from pathlib import Path

CELLS = [(task, model) for task in ("cifar10", "cifar100") for model in ("plain", "residual")]
N, H = 16, 16
CATEGORIES = ("no_hit", "suboptimal", "persistent", "immediate_only", "outside_required")


def price(rows, key, per_row):
    values = sorted(ns for row in rows for ns in row[key])
    if any(len(row[key]) != per_row for row in rows) or any(
        type(ns) is not int or ns <= 0 for ns in values
    ):
        raise ValueError(f"Invalid timing series {key}")
    j = len(values) // 2
    return round(Fraction(values[j - 1] + values[j], 2))


def best_gap(masks, update, check, reference, detections):
    """Exactly minimize work*detections - reference*solves, in integer units.

    Each state records the last check and the entire set of unfinished starts.
    At the same state future expenses and possible detections coincide, so only
    the smallest work to date matters. Every path includes checks 0 and H.
    """
    live = ((1 << N) - 1) & ~masks[0]
    layers = [{live: check * N}] + [{} for _ in range(H)]
    for t in range(1, H + 1):
        current = layers[t]
        for p in range(t):
            cost = (t - p) * update + check
            for old, work in layers[p].items():
                remaining = old & ~masks[t]
                new = work + old.bit_count() * cost
                if remaining not in current or new < current[remaining]:
                    current[remaining] = new
    return min(
        detections * work - reference * (N - active.bit_count())
        for active, work in layers[-1].items()
    )


def classify(paths, k, update, check):
    first = [next((t for t, correct in enumerate(path) if correct >= k), None) for path in paths]
    detections = N - first.count(None)
    if not detections:
        return "no_hit"
    support = sorted({0, H, *(t for t in first if t is not None)})
    successor = dict(zip(support, support[1:]))
    rank = {t: j for j, t in enumerate(support, 1)}
    reference = sum(update * t + check * rank[t] for h in first for t in [H if h is None else h])
    actual, persistent = [0] * (H + 1), [0] * (H + 1)
    for i, (path, h) in enumerate(zip(paths, first)):
        if h is None:
            continue
        for t in range(h, H + 1):
            persistent[t] |= 1 << i
            if path[t] >= k:
                actual[t] |= 1 << i
    immediate = persistent.copy()
    for i, h in enumerate(first):
        if h is not None and 0 < h < H:
            t = successor[h]
            if paths[i][t] < k:
                immediate[t] &= ~(1 << i)
    optimistic, local, complete = [
        best_gap(m, update, check, reference, detections) for m in (persistent, immediate, actual)
    ]
    if not optimistic <= local <= complete <= 0:
        raise ArithmeticError("Inconsistent completion bounds")
    if complete < 0:
        return "suboptimal"
    if optimistic == 0:
        return "persistent"
    if local == 0:
        return "immediate_only"
    return "outside_required"


def ranges(ordered):
    parts = []
    for _, g in groupby(enumerate(ordered), key=lambda pair: pair[1] - pair[0]):
        values = [v for _, v in g]
        parts.append(str(values[0]) if len(values) == 1 else f"{values[0]}-{values[-1]}")
    return ",".join(parts) or "none"


def audit(rows):
    if len(rows) != N * len(CELLS):
        raise ValueError("Expected four complete cells")
    for j, cell in enumerate(CELLS):
        selected = [r for r in rows if (r["task"], r["model"]) == cell]
        base = 84000 + 1000 * j
        if sorted(r["seed"] for r in selected) != list(range(base, base + N)):
            raise ValueError(f"Unexpected seeds in {cell}")
        a = price(selected, "update_ns", H)
        v = price(selected, "a_ns", H + 1)
        print(*cell, "update_ns", a, "a_ns", v)
        outside = []
        for letter in ("a", "b"):
            paths = [r[letter + "_hits"] for r in selected]
            for row, path in zip(selected, paths):
                correct = [int(s, 16).bit_count() for s in row[letter + "_bits"]]
                if path != correct or len(path) != H + 1:
                    raise ValueError("Incorrect trace length or mismatched packed labels")
            classes = {k: classify(paths, k, a, v) for k in range(1, 1001)}
            counts = Counter(classes.values())
            out = {k for k, label in classes.items() if label == "outside_required"}
            outside.append(out)
            print(
                letter.upper(),
                {key: counts[key] for key in CATEGORIES},
                "outside thresholds",
                ranges(sorted(out)),
            )
        both = outside[0] & outside[1]
        print("both panels", len(both), ranges(sorted(both)))


if __name__ == "__main__":
    with Path(sys.argv[1]).open(encoding="utf-8") as stream:
        audit([json.loads(line) for line in stream])
