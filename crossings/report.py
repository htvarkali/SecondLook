"""Rebuild the complete CIFAR development analysis offline, without training."""

import argparse
import json
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from collect import encode, validate
from event_report import event_report
from schedule_report import schedule_report
from training import CELLS, plan

HERE = Path(__file__).resolve().parent
SOURCES = ("PROTOCOL.md", "collect.py", "training.py", "images.py")


def read_records(source):
    config = json.loads((source / "collection.json").read_bytes())
    complete = json.loads((source / "complete.json").read_bytes())
    packed = (source / "paths.jsonl").read_bytes()
    if complete["paths_sha256"] != sha256(packed).hexdigest():
        raise ValueError("Trajectory digest mismatch")
    if not datetime.fromisoformat(complete["utc"]) > datetime.fromisoformat(config["utc"]):
        raise ValueError("Completion predates enrollment")
    if config["config"]["sources"] != {
        name: sha256((HERE / name).read_bytes()).hexdigest() for name in SOURCES
    }:
        raise ValueError("Source differs from the collection")
    rows = [json.loads(line) for line in packed.splitlines()]
    order = list(plan())
    if len(rows) != len(order) or complete["count"] != len(order):
        raise ValueError("Expected all 64 original starts")
    for row, expected in zip(rows, order, strict=True):
        validate(row, expected, config["config"]["splits"][row["task"]])
        if any(type(row[k]) is not int for k in ("setup_ns", "wall_ns")):
            raise ValueError("Expected integer clock values")
        for panel in ("a", "b"):
            if any(len(word) != 250 for word in row[panel + "_bits"]):
                raise ValueError("Malformed correctness vector")
    return rows, config, complete


def clock_table(rows, config):
    values = config["config"]
    lines = [
        "## Measured wall time",
        "",
        f"Recorded in seconds on {values['platform']} {values['machine']} using {values['device'].upper()}, "
        f"PyTorch {values['torch']} and Python {values['python']}. The initial load across both tasks took "
        f"{config['load_ns'] / 1e9:.3f} s and is separate. A, B and audit columns measure synchronized inference and transfer. Other includes switching modes, "
        "aggregating predictions and other within-run overhead. Wall time excludes saving each record. "
        "Each run completed all 160 optimizer updates, 17 evaluations per panel and 17 training audits. "
        "These runs measured the cost of observing trajectories. No competing schedule ran live.",
        "",
        "| Cell | Setup | Updates | A | B | Training audits | Other | Wall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell in (*CELLS, None):
        group = [r for r in rows if cell is None or (r["task"], r["model"]) == cell]
        name = f"CIFAR-{cell[0][5:]} {cell[1]}" if cell else "**All 64**"
        parts = [sum(r["setup_ns"] for r in group)]
        parts += [sum(sum(r[k]) for r in group) for k in ("update_ns", "a_ns", "b_ns", "audit_ns")]
        wall = sum(r["wall_ns"] for r in group)
        parts.extend([wall - sum(parts), wall])
        lines.append("| " + name + " | " + " | ".join(f"{ns / 1e9:.3f}" for ns in parts) + " |")
    return "\n".join(lines)


def pairs(rows, events):
    by_seed = {r["seed"]: r for r in rows}
    lines = [
        "## Audit of every selected pair",
        "",
        "Counts are out of 1,000. Threshold k is chosen on panel A only. Loss is full training-subset mean cross entropy. "
        "A start with no selected pair still enters the primary denominator. See [all events](events.jsonl).",
        "",
        "| Seed | Updates | k | A counts | B counts | Training loss | Confirmed |",
        "|---:|---|---:|---|---|---|---|",
    ]
    for e in events:
        if not e["candidate"]:
            continue
        r = by_seed[e["seed"]]
        j = e["j"]
        a, b, ce = r["a_hits"], r["b_hits"], r["train_ce"]
        lines.append(
            f"| {e['seed']} | {10 * j}–{10 * (j + 1)} | {e['k']} | "
            f"{a[j]} → {a[j + 1]} | {b[j]} → {b[j + 1]} | "
            f"{ce[j]:.7f} → {ce[j + 1]:.7f} | {'Yes' if e['confirmed'] else 'No'} |"
        )
    return "\n".join(lines)


def scope(events):
    n = sum(r["confirmed"] for r in events)
    strict = sum(r["confirmed"] and r["ce_strict"] for r in events)
    return (
        "## What these paths can establish\n\n"
        f"Among {n} confirmed starts, {strict} had strictly decreasing training cross entropy "
        "at all 17 checks. The primary comparison only requires a decrease over ten updates. "
        "A chooses one threshold and time per start with no minimum accuracy. That selection favors drops. "
        "B uses separate images with the same weights, and all seeds reuse both panels. "
        "Other qualifying pairs were left untested. A confirmed drop alone cannot show that a fixed target "
        "was lost or that a selected schedule changed.\n\n"
        "The [construction](../../notes/validation/QUADRATIC.md) concerns worst-case verification for a "
        "specific gradient descent system. These small AdamW networks can test whether the relevant "
        "behavior occurs. Their paths cannot establish computational hardness, population generalization "
        "or a speed advantage. Only 3,200 training images per task were used, without augmentation. "
        "Official test splits remained unused. Full training cross entropy was checked for finiteness. "
        "Individual validation logits were neither saved nor separately checked for finiteness. "
        "The [earlier timing experiment](../../pace/results/REPORT.md) failed its joint speed criterion."
    )


def render(source, dest, figure=True):
    rows, config, complete = read_records(source)
    events, summary = event_report(rows)
    schedules, diagnostics = schedule_report(rows)
    if len(events) != 64 or len(schedules) != 120:
        raise ValueError("Incomplete analysis")
    intro = (
        "# Can validation success disappear as training loss falls?\n\n"
        "[Protocol](../PROTOCOL.md) · [Reproduction](../README.md) · [Paths](paths.jsonl) · "
        "[Events](events.jsonl) · [All schedule comparisons](schedules.jsonl)\n\n"
        "Two networks per dataset, 16 starts per network and 1,088 measured checkpoints. "
        "The unit of replication is a training start.\n\n"
        "![Paired validation results and an illustrative trajectory](figure.png)"
    )
    audit = (
        "## Record integrity\n\n"
        f"Trajectory SHA-256 `{complete['paths_sha256']}`. The [manifest](collection.json) "
        "records split and source digests. [Completion](complete.json) records the ordered batch size and hash. "
        "Each packed correctness vector reconciles with its reported count. All 64 starts were recorded "
        "in the planned order. No restarts or replacements occurred in this collection."
    )
    sections = [
        intro,
        summary,
        diagnostics,
        clock_table(rows, config),
        scope(events),
        pairs(rows, events),
        audit,
    ]
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in [("events", events), ("schedules", schedules)]:
        (dest / f"{name}.jsonl").write_text("".join(encode(x) + "\n" for x in data))
    (dest / "REPORT.md").write_text("\n\n".join(x.strip() for x in sections) + "\n")
    if figure:
        from plot import draw

        draw(rows, events, dest / "figure.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=HERE / "results")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-figure", action="store_true")
    args = p.parse_args()
    render(args.input, args.out, not args.no_figure)
