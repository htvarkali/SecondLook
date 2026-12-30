"""Audit all traces and apply the development gate before any policy choice."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from frontier import ceiling
from run_transfer import (
    LOOK,
    MODES,
    ROOT,
    SEEDS,
    SPARSE,
    STEPS,
    TARGET,
    N,
    digest,
    verify_paths,
)


def check(flag, reason):
    if not flag:
        raise ValueError(reason)


def load(folder):
    meta = json.loads((folder / "session.json").read_bytes())
    log = (folder / "attempts.jsonl").read_bytes()
    check(digest(log) == meta["sha256"] and meta["count"] == len(SEEDS), "Incomplete log")
    for name in [
        "crossings/images.py",
        "transferlab/run_transfer.py",
        "transferlab/analyze.py",
        "transferlab/PROTOCOL.md",
        "synthesis/frontier.py",
    ]:
        check(meta["sources"][name] == digest((ROOT / name).read_bytes()), "Source changed")
    rows = [json.loads(line) for line in log.splitlines()]
    check(tuple(r["seed"] for r in rows) == SEEDS, "Unexpected roster")
    for r in rows:
        check(tuple(x["step"] for x in r["checks"]) == STEPS, "Incomplete path")
        cost = r["setup_ns"]
        for x in r["checks"]:
            ref = verify_paths(x["paths"], r["seed"], x["step"])
            check((x["count"], x["bits"]) == (ref["count"], ref["bits"]), "Inconsistent reference")
            sec = np.unpackbits(np.frombuffer(bytes.fromhex(x["secondary_bits"]), np.uint8))
            check(len(sec) == 1000 and int(sec.sum()) == x["secondary"], "Bad secondary")
            clocks = [x["secondary_ns"], x["update_ns"]] + [p["ns"] for p in x["paths"]]
            check(all(type(v) == int and v > 0 for v in clocks), "Clock error")
            cost += sum(clocks)
        check(0 < r["setup_ns"] and cost <= r["wall_ns"], "Bad time decomposition")
    check(
        meta["elapsed_ns"] >= sum(r["wall_ns"] for r in rows) + meta["load_ns"] + meta["warm_ns"],
        "Session clock error",
    )
    return meta, rows


def subset(rows, steps):
    endpoints = []
    counts = []
    training = direct = 0
    for r in rows:
        for x in r["checks"]:
            training += x["update_ns"]
            if x["step"] in steps:
                counts.append(x["count"])
                direct += next(p["ns"] for p in x["paths"] if p["mode"] == "direct")
                if x["count"] >= TARGET:
                    break
        endpoints.append(x)
    return endpoints, counts, training, direct


def report(meta, rows):
    prices = {
        m: sum(p["ns"] for r in rows for x in r["checks"] for p in x["paths"] if p["mode"] == m)
        for m in MODES
    }
    blocks = len(rows) * len(STEPS)
    print("# Can a single partial check save 5% at a 55% target?\n")
    print(
        f"Development only. Frozen at `{meta['freeze']}` on {meta['device_name']} ({meta['device']}). Three starts ran through step 1,200. Each checkpoint included all five paths and a separate 1,000-image secondary check. Full collection took {meta['elapsed_ns'] / 1e9:.2f} s including {meta['warm_ns'] / 1e9:.2f} s warm-up and {meta['load_ns'] / 1e9:.2f} s loading. No separate live stopping arms were run.\n"
    )
    print(
        "| Seed | Setup s | Updates s | All-in s | Final panel | Final secondary | Dense hit | Sparse hit |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        last = row["checks"][-1]

        def first(grid):
            return next(
                (x["step"] for x in row["checks"] if x["step"] in grid and x["count"] >= TARGET),
                "miss",
            )

        print(
            f"| {row['seed']} | {row['setup_ns'] / 1e9:.3f} | {sum(x['update_ns'] for x in row['checks']) / 1e9:.3f} | {row['wall_ns'] / 1e9:.3f} | {last['count'] / 60:.2f}% | {last['secondary'] / 10:.1f}% | {first(STEPS)} | {first(SPARSE)} |"
        )
    print("\nMean path prices across all 30 checkpoints, including the post-hit observations.\n")
    for m, v in prices.items():
        print(f"- {m} took {v / blocks / 1e6:.3f} ms.")
    print(
        "\nEach schedule uses the actual update intervals and direct timings through its own first hit or horizon. These cost reconstructions omit setup, unselected checks, auditing and the other forced paths. The model then uses the same updates with mean validation prices, leaving the model residual equal to observed training. Secondary accuracy averages all three endpoints, including misses.\n"
    )
    print(
        "| Schedule | Checks | Hits | Updates s | Direct s | s/start | s/hit | Endpoint secondary | Model s | Eager ceiling | Deferred ceiling |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    go = True
    for label, steps in (("Dense", STEPS), ("Sparse", SPARSE)):
        ends, counts, train, direct = subset(rows, steps)
        hits = sum(k >= TARGET for k in counts)
        check(hits == sum(x["count"] >= TARGET for x in ends), "Unexpected endpoint")
        perf = (train + direct) / 1e9
        ratio = f"{perf / hits:.3f}" if hits else "undefined"
        secondary = sum(x["secondary"] for x in ends) / len(ends) / 10
        model = (train + len(counts) * prices["direct"] / blocks) / 1e9
        values = []
        for tag in ("eager", "deferred"):
            pair = (prices[tag + "_reject"], prices[tag + "_complete"])
            value = (
                ceiling(N, TARGET, counts, prices["direct"], {LOOK: pair}, Fraction(train), blocks)[
                    "shared"
                ]
                if hits
                else None
            )
            values.append("undefined" if value is None else f"{float(value):.4f}%")
            if tag == "deferred":
                go = go and hits >= 2 and value >= 5
        print(
            f"| {label} | {len(counts)} | {hits}/3 | {train / 1e9:.3f} | {direct / 1e9:.3f} | {perf / 3:.3f} | {ratio} | {secondary:.2f}% | {model:.3f} | {values[0]} | {values[1]} |"
        )
    print(
        "\n**Development gate "
        + (
            "passed. A separate locked evaluation would be required."
            if go
            else "failed. Stop this variant."
        )
        + "** Both schedules require at least two hits and a deferred gain ceiling of at least 5% per verified hit. A ceiling uses an oracle that already knows the full count. Even a high ceiling cannot establish a real speedup. These conditional calculations do not cover alternative sampling, clocks or workloads."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    report(*load(parser.parse_args().folder))
