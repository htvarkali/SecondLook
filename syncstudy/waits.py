"""Development profiling only. Random images, fixed network, externally forced routes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

import numpy as np
import torch

from fused import classify, read_bits
from overhead import synthetic

ROUTES = {
    "full": (6000,),
    "early": (2560,),
    "middle": (2560, 4096),
    "bypass": (2560, 6000),
    "through": (2560, 4096, 6000),
}
# Defer each transfer until all known chunks have been dispatched. This is
# a diagnostic counterfactual. A real screen cannot know its route in advance.
MODES = [(name, False) for name in ROUTES] + [
    (name, True) for name in ("middle", "bypass", "through")
]
ROUNDS = 24


def order():
    plans = {}
    for width in (100, 200):
        rng = np.random.default_rng(929313 + width)
        plans[width] = []
        for _ in range(ROUNDS // 8):
            perm = rng.permutation(8)
            for shift in rng.permutation(8):
                plans[width].append(
                    [MODES[perm[(shift + i) % 8]] for i in (0, 1, 7, 2, 6, 3, 5, 4)]
                )
    for i in range(ROUNDS):
        for width in (100, 200) if i % 2 == 0 else (200, 100):
            for route, defer in plans[width][i]:
                yield i, width, route, defer


@torch.inference_mode()
def measure_path(model, panel, route, defer):
    x, y = panel
    left = 0
    parts = []
    counts = []
    pending = []

    def receive(buffer):
        bits = read_bits(buffer)
        counts.append(int(bits.sum()) + (counts[-1] if counts else 0))
        parts.append(bits)

    for right in ROUTES[route]:
        scores = torch.cat([model(x[i : min(i + 512, right)]) for i in range(left, right, 512)])
        buffer = classify(scores, y[left:right])
        if defer:
            pending.append(buffer)
        else:
            receive(buffer)
        left = right
    for buffer in pending:
        receive(buffer)
    return np.concatenate(parts).tobytes(), counts


def collect(path):
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("Apple MPS with fallback disabled required")
    torch.set_num_threads(1)
    panels = {k: synthetic(k) for k in (100, 200)}
    ref = {}

    def check(width, name, result):
        bits, counts = result
        if bits != ref[width][: ROUTES[name][-1]] or counts != [
            sum(bits[:n]) for n in ROUTES[name]
        ]:
            raise ValueError("Correctness disagreement")
        return hashlib.sha256(bits).hexdigest()

    for width, pair in panels.items():
        ref[width] = measure_path(*pair, "full", False)[0]
        for name, defer in MODES:
            check(width, name, measure_path(*pair, name, defer))
    with path.open("x") as f:
        for i, width, name, defer in order():
            model, panel = panels[width]
            torch.mps.synchronize()
            start = perf_counter_ns()
            result = measure_path(model, panel, name, defer)
            torch.mps.synchronize()
            ns = perf_counter_ns() - start
            row = dict(
                round=i,
                width=width,
                route=name,
                deferred=defer,
                ns=ns,
                sha256=check(width, name, result),
            )
            print(json.dumps(row, sort_keys=True), file=f, flush=True)


def summarize(path):
    data = [json.loads(line) for line in path.read_bytes().splitlines()]
    if [(r["round"], r["width"], r["route"], r["deferred"]) for r in data] != list(order()):
        raise ValueError("Changed order or incomplete profile")
    print(
        "| Classes | Route | Immediate ms | Deferred ms | Difference ms | Median paired difference ms |"
    )
    print("|---:|---|---:|---:|---:|---:|")
    for width in (100, 200):
        for route in ROUTES:
            rows = [r for r in data if r["width"] == width and r["route"] == route]
            if len({r["sha256"] for r in rows}) != 1 or any(r["ns"] <= 0 for r in rows):
                raise ValueError("Invalid record")
            a, b = ([r["ns"] / 1e6 for r in rows if r["deferred"] == d] for d in (False, True))
            detail = "— | — | —"
            if b:
                diff = [x - y for x, y in zip(a, b, strict=True)]
                detail = f"{mean(b):.3f} | {mean(diff):+.3f} | {median(diff):+.3f}"
            print(f"| {width} | {route} | {mean(a):.3f} | {detail} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    if args.measure:
        collect(args.path)
    summarize(args.path)
