"""Offline price sensitivity over reviewed timings. Never launch a trainer."""

import argparse
import csv
import hashlib
import io
import json
from fractions import Fraction as F
from functools import lru_cache
from math import comb
from pathlib import Path

BASE = Path(__file__).resolve().parent
ARMS = ("multi", "one", "reuse", "pair", "period", "tail")
RATES = (F(0), F(1, 4), F(1, 2), F(1))


def binomial_row(n, last):
    values = [1]
    for j in range(last):
        values.append(values[-1] * (n - j) // (j + 1))
    return values


@lru_cache(maxsize=16)
def first_reject(plan):
    """Numbers of prefixes first rejected at each look and count."""
    prior = []
    for size, stop in plan:
        counts = binomial_row(size, stop)
        for previous, rejected in prior:
            ext = binomial_row(size - previous, stop)
            for g, count in enumerate(rejected):
                for h in range(g, stop + 1):
                    counts[h] -= count * ext[h - g]
        if any(count < 0 for count in counts):
            raise ValueError("Invalid first-rejection partition")
        prior.append((size, tuple(counts)))
    return tuple(prior)


@lru_cache(maxsize=256)
def miss_rate(n, correct, plan):
    """Exact probability of an early rejection on a fixed binary vector."""
    total = 0
    for size, rejected in first_reject(plan):
        left = n - size
        suffix = comb(left, correct)
        for g, count in enumerate(rejected):
            total += count * suffix
            r = correct - g
            if r == left + 1:
                suffix = 1
            elif 0 < r <= left:
                suffix = suffix * r // (left - r + 1)
            elif r <= 0:
                suffix = 0
    return F(total, comb(n, correct))


def conditional(groups, arm):
    if arm not in ("one", "multi", "reuse", "pair"):
        return ""
    amounts = []
    for g in groups:
        base = g["dense"]
        if not base["solved"]:
            continue
        target = base["target"]
        if target not in (640, 2400) or not target <= base["final_correct"] <= 8000:
            raise ValueError("Invalid first-hit count")
        if arm == "one":
            plan = ((1024, 275 if target == 2400 else 63),)
        else:
            counts = (57, 270, 868) if target == 2400 else (9, 60, 214)
            plan = tuple(zip((256, 1024, 3072), counts))
        risk = miss_rate(8000, base["final_correct"], plan)
        if risk > F(1, 100):
            raise ValueError("Error budget exceeded")
        amounts.append(risk)
    return f"{float(sum(amounts)):.6g}"


def cost(row, price):
    return row["wall_ns"] - (1 - price) * row["validation_ns"]


def lower_cost(group, price):
    return min(cost(group[name], price) for name in ("dense", "twin"))


def interval(groups, name, factor=F(19, 20)):
    """Exact sublevel set of candidate cost minus factor times control envelope."""
    knots = {F(0), F(1)}
    for group in groups:
        a, b = group["dense"], group["twin"]
        slope = a["validation_ns"] - b["validation_ns"]
        if slope:
            cross = 1 - F(a["wall_ns"] - b["wall_ns"], slope)
            if 0 < cross < 1:
                knots.add(cross)

    def excess(z):
        return sum(cost(g[name], z) - factor * lower_cost(g, z) for g in groups)

    nodes = sorted((z, excess(z)) for z in knots)
    feasible = [x for x, y in nodes if y <= 0]
    for (a, y), (b, v) in zip(nodes, nodes[1:]):
        if y * v < 0:
            feasible.append(a - (b - a) * y / (v - y))
    return (min(feasible), max(feasible)) if feasible else None


def compare(groups, arm):
    def outcome(r):
        return r["solved"], r["stop"], r["secondary"]

    different = sum(
        any(outcome(g[arm]) != outcome(g[n]) for n in ("dense", "twin")) for g in groups
    )
    solves = sum(g[arm]["solved"] for g in groups)
    result = dict(arm=arm, disagreements=different, solves=solves)
    matched = not different and solves > 0
    region = interval(groups, arm) if matched else None
    for z in RATES:
        ref = sum(lower_cost(g, z) for g in groups)
        bill = sum(cost(g[arm], z) for g in groups)
        result["saved_" + str(int(100 * z))] = (
            f"{float(100 * (1 - bill / ref)):.4f}" if matched else ""
        )
    result["interval"] = (
        ("..".join(map(str, region)) if region else "empty") if matched else "undefined"
    )
    result["passes_quarter"] = bool(region and region[0] <= F(1, 4) <= region[1])
    return result


def render(source):
    raw = (source / "attempts.jsonl").read_bytes()
    done = json.loads((source / "done.json").read_bytes())
    summary = json.loads((source / "analysis.json").read_bytes())
    if done["sha256"] != hashlib.sha256(raw).hexdigest() or done["count"] != 512:
        raise ValueError("Timing archive changed")
    rows = [json.loads(row) for row in raw.splitlines()]
    if len(rows) != 512:
        raise ValueError("Need the full reviewed roster")
    lookup = {}
    for r in rows:
        if not 0 < r["validation_ns"] < r["wall_ns"]:
            raise ValueError("Bad measurement")
        arms = lookup.setdefault((r["task"], r["model"], r["seed"]), {})
        if r["arm"] in arms:
            raise ValueError("Duplicate arm")
        arms[r["arm"]] = r
    if len(lookup) != 64 or any(set(g) != {*ARMS, "dense", "twin"} for g in lookup.values()):
        raise ValueError("Incomplete pairing")

    records = []
    for c in summary["cells"]:
        task, model = c["task"], c["model"]
        groups = [lookup.pop((task, model, i)) for i in c["seeds"]]
        if len(groups) != 16:
            raise ValueError("Incomplete cell")
        for arm in ARMS:
            records.append(
                dict(
                    task=task,
                    model=model,
                    expected_misses=conditional(groups, arm),
                    **compare(groups, arm),
                )
            )
    if lookup or len(records) != 24:
        raise ValueError("Unused observations")

    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    k = sum(row["passes_quarter"] for row in records if row["arm"] == "multi")
    result = "met" if k == 4 and summary["overall"] else "not met"
    lines = [
        "# Would savings survive cheaper monitoring?",
        "",
        f"**Joint sensitivity criterion {result}.** Multi clears the quarter-price cost and agreement test in {k} of 4 cells. The original overall timing and integrity decision was {'pass' if summary['overall'] else 'fail'}. A failed original decision stays failed.",
        "",
        "Each column reprices only the recorded validation component. A price of 25% divides those charges by four for every arm. The full price uses the original clocks against the faster of the two dense controls chosen separately for each start. That hindsight choice is a deliberately demanding sensitivity reference. It differs from the original mean control.",
        "",
        "| Data | Network | Arm | Differences | Hits | Free | 25% | 50% | Full |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in records:
        values = [row["saved_" + str(x)] or "—" for x in (0, 25, 50, 100)]
        lines.append(
            "| "
            + " | ".join(
                [
                    row["task"],
                    row["model"],
                    row["arm"],
                    str(row["disagreements"]),
                    str(row["solves"]),
                    *values,
                ]
            )
            + " |"
        )
    lines += [
        "",
        "Entries show percent savings in total bill per detection with every failure charged. A dash means a disagreement with either control in detection, stopping step or secondary score, or zero detections. The CSV lists exact price intervals attaining at least 5% savings. Only multi at 25% enters the new joint rule.",
        "",
        "## How vulnerable were the observed first hits?",
        "",
        "Expected first-hit misses under a fresh uniform reordering of these fixed binary predictions. Each sum covers the 16 dense starts in its cell and also bounds the probability of any first-hit miss there. This uses the recorded canonical dense terminal counts. It requires an unchanged training path and predictions independent of evaluation order. If the integrity audit failed, these are hypothetical binary-vector calculations only.",
        "",
        "| Dataset | Network | Dense hits | One look | Three looks |",
        "|---|---|---:|---:|---:|",
    ]
    for i in range(0, 24, 6):
        multi, one = records[i : i + 2]
        hits = summary["cells"][i // 6]["arms"]["dense"]["solves"]
        lines.append(
            f"| {multi['task']} | {multi['model']} | {hits} | {one['expected_misses']} | {multi['expected_misses']} |"
        )
    lines += [
        "",
        "The three order-reuse choices have identical first-hit marginals under this model. A zero sum with no dense hits is vacuous. A missed first hit may still be recovered at a later step. No distribution on future trained networks is assumed.",
        "",
        "This exploratory accounting exercise holds timings and stops fixed. It cannot predict generalization to a smaller panel, a new task, a different accelerator or a modified training rule. It introduces no new training data, confidence interval or independent timing result.",
        "",
        "[Method](../../../trial/TRANSFER.md) · [Source timings](../../../trial/results/REPORT.md) · [Exact intervals](probe.csv)",
    ]
    return {"probe.csv": data.getvalue().encode(), "NOTE.md": ("\n".join(lines) + "\n").encode()}


def execute(stage):
    root = BASE.parent / "frontiers"
    keys = [s for s in (root / "NEXT.md").read_text().splitlines() if s.startswith("Probe ")]
    if keys != ["Probe 3 | validation | 1"]:
        raise ValueError("Unrecognized follow-up")
    folder = root / "results" / "probe-3"
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in render(BASE / "results").items():
        path = folder / name
        if stage == "run" and not path.exists():
            with path.open("xb") as f:
                f.write(data)
        if not path.is_file() or path.is_symlink() or path.read_bytes() != data:
            raise ValueError("Missing or changed " + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("run", "replay"))
    stage = parser.parse_args().stage
    execute(stage)
    print("Verified validation " + stage)
