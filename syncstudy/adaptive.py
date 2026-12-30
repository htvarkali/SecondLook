"""Probe 5. Conditional savings under fixed, certified count envelopes."""

import argparse
import csv
import io
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

import jump
import subsets
from optimizer import risk

BASE = Path(__file__).resolve().parent
LATE = BASE.parent / "late"
OUTPUT = BASE.parent / "frontiers/results/probe-5"
PRICES = [(250, 6000), (0, 6000), (125, 6000), (500, 6000), (250, 250), (250, 12000)]
PAIR = {"noisy100": (181, 201, 305), "tiny200": (37, 44, 64)}
TOL = 1e-6


def inputs(task, params):
    target = params["target"]
    dev = []
    test = []
    for line in (LATE / "calibration/paths.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        if row["task"] == task:
            for k in row["counts"][params["start"] // 10 - 1 :]:
                dev.append(k)
                if k >= target:
                    break
    seeds = set()
    for line in (BASE / "results/attempts.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        if row["task"] == task and row["arm"] == "fast":
            seeds.add(row["seed"])
            counts = [z["count"] for z in row["checks"]]
            if not counts or any(k >= target for k in counts[:-1]):
                raise ValueError("Bad control path")
            test.extend(counts)
    if len(seeds) != 36 or sum(k < target for k in dev) != params["below_checks"]:
        raise ValueError("Unexpected paths")
    return dev, test


def metrics(grid, cuts, policy, paths, target):
    return np.array(
        [list(jump.evaluate(grid, cuts, policy, counts, target).values()) for counts in paths]
    )


def controls(task, params, paths):
    t = params["target"]
    n, c = params["prefix"], params["cutoff"]
    a, u, b = PAIR[task]
    one = subsets.schedule([n], [c], t, 1)
    two = subsets.schedule([2560, 4096], [a, b], t, 3)
    two[1][u + 1 :] = [0] * (len(two[1]) - u - 1)
    for grid, cuts in [([n], [c]), ([2560, 4096], [a, b])]:
        if risk(6000, t, grid, cuts) > Fraction(1, 100):
            raise ValueError("Invalid control risk")
    return {
        "full": np.zeros((2, 3)),
        "one": metrics([n], [c], one, paths, t),
        "pair": metrics([2560, 4096], [a, b], two, paths, t),
    }


def compare(rule, target, paths):
    grid = rule["grid"]
    prob = Fraction(rule["other_ticks"], rule["ticks"])
    parts = [(1 - prob, rule["safe"]), (prob, rule["other"])]
    bound = sum(p * risk(6000, target, grid, cuts) for p, cuts in parts)
    if not 0 <= prob <= 1 or bound > Fraction(1, 100):
        raise ValueError("Invalid randomized envelope")
    dev = paths[0]
    tables = [subsets.scores(grid, cuts, dev, target) for _, cuts in parts]
    for fee, penalty in PRICES:
        weights = np.array([1.0, -fee, -penalty])
        result = {"fixed": np.zeros((2, 3)), "adaptive": np.zeros((2, 3))}
        decisions = {"fixed": [], "adaptive": []}
        for (p, cuts), table in zip(parts, tables, strict=True):
            mask = int(np.argmax(table @ weights))
            fixed = subsets.schedule(grid, cuts, target, mask)
            policy = jump.fit(grid, cuts, dev, target, fee, penalty)
            a = metrics(grid, cuts, policy, paths, target)
            f = metrics(grid, cuts, fixed, paths, target)
            if not np.allclose(f[0], table[mask], atol=1e-7, rtol=1e-9):
                raise ValueError("Enumeration disagrees with individual policy")
            if (a[0] - f[0]) @ weights < -TOL:
                raise ValueError("Development optimum below feasible value")
            result["adaptive"] += float(p) * a
            result["fixed"] += float(p) * f
            decisions["fixed"].append(mask)
            decisions["adaptive"].append(grid[policy[0][0] - 1] if policy[0][0] else 0)
        yield fee, penalty, weights, result, decisions


def calculate():
    params = json.loads((LATE / "calibration/policy.json").read_bytes())
    diagnostic = json.loads((LATE / "diagnostic.json").read_bytes())
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(
        (
            "task fee penalty rule fixed_masks_or_first_lengths dev_saved dev_extra_reads dev_misses "
            "dev_net test_saved test_extra_reads test_misses test_net"
        ).split()
    )
    notes = [
        "# Adaptive read selection on fixed paths",
        "",
        "Conditional expectations in image equivalents over previously measured paths. These are neither observed clock savings nor new training runs.",
        "",
    ]
    gates = []
    for task in PAIR:
        t = params[task]["target"]
        paths = inputs(task, params[task])
        baseline = controls(task, params[task], paths)
        notes.extend(
            [
                f"## {task}",
                "",
                f"{len(paths[0])} development checks and {len(paths[1])} control checks on 36 starts.",
                "",
                "| Read cost | Miss cost | Full | One | Pair | Best fixed on development | Adaptive | Margin over strongest control |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for fee, penalty, w, stats, decisions in compare(diagnostic[task]["rule"], t, paths):
            net = {}
            for name, (dev, test) in (baseline | stats).items():
                for counts, x in zip(paths, (dev, test), strict=True):
                    failures = sum(k < t for k in counts)
                    if (
                        x[0] > 6000 * failures + TOL
                        or x[2] > 0.01 * (len(counts) - failures) + TOL
                        or not np.isfinite(x).all()
                    ):
                        raise ValueError("Invalid totals")
                net[name] = test @ w
                detail = "/".join(map(str, decisions.get(name, [])))
                writer.writerow([task, fee, penalty, name, detail, *dev, dev @ w, *test, net[name]])
            margin = net["adaptive"] - max(v for k, v in net.items() if k != "adaptive")
            notes.append(
                f"| {fee} | {penalty} | "
                + " | ".join(f"{v:.3f}" for v in [*net.values(), margin])
                + " |"
            )
            if (fee, penalty) == PRICES[0]:
                gates.append(margin > TOL)
        notes.append("")
    notes.extend(
        [
            "**Joint modeled improvement — " + ("pass" if all(gates) else "fail") + ".**",
            "",
            "Only the first row per task determines the decision. The other prices measure sensitivity. The calculation omits actual recovery paths, device-specific batch effects, reorder time and policy implementation costs. See [the design](../../../syncstudy/ADAPTIVE.md).",
            "",
        ]
    )
    return {"NOTE.md": "\n".join(notes), "probe.csv": table.getvalue()}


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
    print("Verified adaptive " + args.mode)
