"""Paired-review probe 4. Offline prices on released counts only, with no training."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np

from optimizer import expected, fit

BASE = Path(__file__).resolve().parent
OUTPUT = BASE.parent / "frontiers/results/probe-4"
GRIDS = {"early_pair": [1536, 3584], "thirds": [2048, 4096], "quarters": [1536, 3072, 4608]}


def load(name):
    return [json.loads(line) for line in (BASE / name).read_bytes().splitlines()]


def prices(classes, observations):
    part = [r for r in observations if r["classes"] == classes and r["arm"].startswith("packed_")]
    times = {(r["arm"], r["round"]): r["ns"] for r in part}
    if len(times) != 64 or len(part) != 64 or len({r["bits_sha256"] for r in part}) != 1:
        raise ValueError("Incomplete packed timing records")
    delta = sum(times["packed_many", i] - times["packed_single", i] for i in range(32))
    if delta <= 0:
        raise ValueError("Nonpositive incremental price")
    return delta / (32 * (10 if classes == 100 else 9))


def development(task, p, paths):
    counts = []
    for row in paths:
        if row["task"] == task:
            for k in row["counts"][p["start"] // 10 - 1 :]:
                counts.append(k)
                if k >= p["target"]:
                    break
    if sum(k < p["target"] for k in counts) != p["below_checks"]:
        raise ValueError("Wrong failure count")
    return counts


def profile(counts, target, rule):
    if rule is None:
        return (0.0, 0.0, 0.0)
    saved, miss, visits = expected(6000, counts, rule, include_looks=True)
    hits = np.asarray(counts) >= target
    return float(saved[~hits].sum()), float(visits.sum()), float(miss[hits].sum())


def choose(stats, price, fee):
    def value(x):
        return x[0] * price - x[1] * fee

    dev = {name: value(pair[0]) for name, pair in stats.items()}
    test = {name: value(pair[1]) for name, pair in stats.items()}
    selected = max(dev, key=dev.get)
    return selected, dev, test, test[selected] > max(0, test["one"])


def calculate():
    diagnostic = json.loads((BASE / "diagnostic.json").read_bytes())
    policy = json.loads((BASE / "calibration/policy.json").read_bytes())
    history = load("calibration/paths.jsonl")
    observed = load("results/attempts.jsonl")
    clocks = load("overhead.jsonl")
    table = []
    notes = [
        "# Sparse checks at measured decision prices",
        "",
        "Exploratory fixed-path projections. These calculations give no credit for skipping a successful check. They omit setup, fit, recovery and any change in optimizer time. The price model does not establish timing gains. See [design](../../../late/SPARSE.md).",
        "",
    ]
    verdict = []
    for task, classes in [("noisy100", 100), ("tiny200", 200)]:
        p = policy[task]
        dev = development(task, p, history)
        errors = [k for k in dev if k < p["target"]]
        rule = dict(
            grid=[p["prefix"]], safe=[p["cutoff"]], other=[p["cutoff"]], ticks=1, other_ticks=0
        )
        rules = {"tail": None, "one": rule}
        for label, grid in GRIDS.items():
            rules[label] = fit(6000, p["target"], grid, errors)
        rules["many"] = diagnostic[task]["rule"]
        test = [
            z["count"]
            for r in observed
            if r["task"] == task and r["arm"] == "tail"
            for z in r["checks"]
        ]
        if len(test) != diagnostic[task]["checks"]:
            raise ValueError("Unmatched observations")
        stats = {
            name: (profile(dev, p["target"], rule), profile(test, p["target"], rule))
            for name, rule in rules.items()
        }
        fee = prices(classes, clocks)
        price = diagnostic[task]["linear_price_model"]["equivalent_ns_per_image"]
        notes.extend(["## " + task, ""])
        for factor in (1.0, 0.5, 0.0):
            selected, a, b, passes = choose(stats, price, fee * factor)
            if factor == 1.0:
                verdict.append(passes)
            for name, pair in stats.items():
                table.append(
                    [
                        task,
                        factor,
                        name,
                        int(name == selected),
                        price,
                        fee * factor,
                        *pair[0],
                        a[name] / 1e6,
                        *pair[1],
                        b[name] / 1e6,
                    ]
                )
            notes.append(
                f"- At {factor:.0%} of the packed price, development selected {selected}. Projected monitoring savings against full late over all 16 starts are {b[selected] / 1e6:.3f} ms. One look gives {b['one'] / 1e6:.3f} ms. Expected first misses for the selection are {stats[selected][1][2]:.5f}. Strict improvement over both controls is {passes}."
            )
        notes.append("")
    notes += [
        "**Joint primary price criterion — " + ("pass" if all(verdict) else "fail") + ".**",
        "",
        "This reuses the same paths and measured prices. The half-frequency alternative permits delays and is outside this fixed-grid comparison.",
        "",
    ]
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(
        "task factor rule selected image_ns decision_ns dev_images_saved dev_visits dev_expected_misses dev_net_ms test_images_saved test_visits test_expected_misses test_net_ms".split()
    )
    writer.writerows(table)
    return {"NOTE.md": "\n".join(notes), "probe.csv": text.getvalue()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "replay"))
    args = parser.parse_args()
    for name, text in calculate().items():
        path = OUTPUT / name
        if args.mode == "run":
            with path.open("x") as f:
                f.write(text)
        elif path.read_bytes() != text.encode():
            raise ValueError("Replay mismatch")
    print("Verified sparse " + args.mode)
