"""Planning sensitivity using the 64 published 1,000+1,000-panel trajectories.

Runs with python 3.12, numpy and scipy. This does not invoke the trainer.
"""

import csv
import json
from argparse import ArgumentParser
from itertools import groupby
from pathlib import Path
from statistics import median

import numpy as np
from scipy.special import gammaln

N = 8000
ALPHA = 0.01
MULTI = (256, 1024, 3072)
ROOT = Path(__file__).resolve().parent
PATH = ROOT.parent / "crossings/results/paths.jsonl"
LOGS = gammaln(np.arange(N + 1) + 1)


def logchoose(n, k):
    n, k = np.broadcast_arrays(n, k)
    valid = (k >= 0) & (k <= n)
    return np.where(
        valid, LOGS[n] - LOGS[np.where(valid, k, 0)] - LOGS[np.where(valid, n - k, 0)], -np.inf
    )


def prefix_law(k, m):
    # Rows are K values, columns observed hits.
    K = np.atleast_1d(k)[:, None]
    s = np.arange(m + 1)[None, :]
    return np.exp(logchoose(m, s) + logchoose(N - m, K - s) - logchoose(N, K))


def boundaries(k, looks):
    # P(survived prior looks | S_m = s) is independent of total K.
    m0 = 0
    survivor = np.ones(1)
    spent = 0.0
    result = []
    for i, m in enumerate(looks):
        s, j = np.arange(m + 1)[:, None], np.arange(m0 + 1)[None, :]
        kernel = np.exp(logchoose(m0, j) + logchoose(m - m0, s - j) - logchoose(m, s))
        survivor = kernel @ survivor
        # No reallocation of actual overshoot beyond the cumulative budget.
        hit_prob = prefix_law(k, m)[0] * survivor
        cuts = np.flatnonzero(spent + hit_prob.cumsum() <= (i + 1) * ALPHA / len(looks))
        cutoff = int(cuts[-1]) if cuts.size else -1
        result.append((m, cutoff, survivor[: cutoff + 1].copy()))
        survivor[: cutoff + 1] = 0
        spent += hit_prob[: cutoff + 1].sum()
        m0 = m
    return result, spent


def expected(samples, k, looks):
    # Expected number of images and early synchronizations through this checkpoint.
    # This allows arbitrary dependence of the screen order between checkpoints.
    bounds, spent = boundaries(k, looks)
    values, idx = np.unique(samples, return_inverse=True)
    images = np.full(len(values), float(N))
    sync = np.zeros(len(values))
    reject = np.zeros(len(values))
    for m, c, prob in bounds:
        sync += 1 - reject
        early = prefix_law(values, m)[:, : c + 1] @ prob
        images -= early * (N - m)
        reject += early
    return (
        tuple(x[idx.reshape(samples.shape)] for x in (images, sync, reject)),
        [c for m, c, p in bounds],
        spent,
    )


def score(samples, k, method, schedule, a, v, setup, sync_ms):
    images, sync, miss = method
    work = success = extra = lost = delayed = absent = 0
    for j, path in enumerate(samples):
        steps = [t for t in schedule if path[t] >= k]
        stop = steps[0] if steps else 16
        first = next((t for t in range(1, 17) if path[t] >= k), None)
        if first is not None:
            absent += not steps
            delayed += bool(steps and stop > first)
        work += setup + stop * a
        success += bool(steps)
        for t in schedule:
            if t <= stop:
                work += v * images[j, t] / N + sync_ms * sync[j, t]
        if steps:
            p = miss[j, stop]
            lost += p
            extra += p * ((16 - stop) * a + sum(v + sync_ms * 3 for t in schedule if t > stop))
    return dict(
        lower=work / success if success else float("inf"),
        upper=(work + extra) / (success - lost) if success else float("inf"),
        solves=success,
        missed_by_schedule=absent,
        delayed_by_schedule=delayed,
        first_misses_upper=lost,
        schedule=list(schedule),
    )


def price(rows):
    clock = lambda key: median(x for r in rows for x in r[key]) / 1e6
    return clock("update_ns"), 8 * clock("a_ns"), median(r["setup_ns"] for r in rows) / 1e6


def cell_summary(rows, k):
    # Repeat each original validation image four times to obtain a synthetic fixed panel.
    samples = 4 * np.array([np.add(r["a_hits"], r["b_hits"]) for r in rows])
    methods = {
        "full": (np.full(samples.shape, N), np.zeros(samples.shape), np.zeros(samples.shape))
    }
    for looks in [(256,), (512,), (1024,), (2048,), MULTI]:
        key = str(looks[0]) if len(looks) == 1 else "multi"
        methods[key], cuts, spent = expected(samples, k, looks)
        print("cutoffs", k, key, cuts, round(spent, 8))
    options = sorted(
        {
            tuple(sorted({16, *range(start, 16, stride)}))
            for start in range(1, 17)
            for stride in range(1, 17)
        }
    )
    a, v, setup = price(rows)
    fit = lambda s: score(samples, k, methods["full"], s, a, v, setup, 0)
    late = min(options, key=lambda s: (fit(s)["upper"], len(s), s))
    first = min(next((j for j in range(1, 17) if path[j] >= k), 16) for path in samples)
    schedules = {
        "dense": tuple(range(1, 17)),
        "late": late,
        "earliest": tuple(range(first, 17)),
        "end": (16,),
        "dense_zero": tuple(range(17)),
        "late_zero": (0, *late),
    }
    for sync in (0, 2, 5):
        for name, schedule in schedules.items():
            for key, method in methods.items():
                result = score(samples, k, method, schedule, a, v, setup, sync)
                yield dict(
                    task=rows[0]["task"],
                    model=rows[0]["model"],
                    target=k,
                    interval_ms=a,
                    panel_ms=v,
                    setup_ms=setup,
                    sync_ms=sync,
                    grid=name,
                    rule=key,
                    **result,
                )


def main(path, out):
    rows = sorted(map(json.loads, path.read_text().splitlines()), key=lambda x: x["seed"])
    if len(rows) != 64 or len({r["seed"] for r in rows}) != 64:
        raise ValueError("Expected 64 distinct archived starts")
    groups = groupby(rows, key=lambda r: (r["task"], r["model"]))
    results = []
    for (task, model), it in groups:
        batch = list(it)
        if len(batch) != 16:
            raise ValueError("Unexpected cell size")
        results.extend(cell_summary(batch, 2400 if task == "cifar10" else 640))
    with out.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for r in results:
        if (
            r["sync_ms"] == 2
            and r["grid"] in ("dense", "late", "earliest")
            and r["rule"] in ("full", "1024", "multi")
        ):
            print(
                r["task"],
                r["model"],
                r["grid"],
                r["rule"],
                round(r["lower"], 1),
                round(r["upper"], 1),
                r["solves"],
                r["missed_by_schedule"],
                r["delayed_by_schedule"],
                r["schedule"],
            )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--input", type=Path, default=PATH)
    parser.add_argument("--out", type=Path, default=ROOT / "feasibility.csv")
    args = parser.parse_args()
    main(args.input, args.out)
