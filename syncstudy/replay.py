"""Verify all receipts and reproduce the report offline, without image data or MPS."""

import argparse
import json
from pathlib import Path

from check_sync import audit
from live import digest, encode
from run_sync import ARMS, BASE, ROOT, TASKS, certify, sources
from stats_sync import analyze


def replay(folder):
    info = json.loads((folder / "session.json").read_bytes())
    raw = (folder / "attempts.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    observed = sum(r["wall_ns"] + r["audit_ns"] for r in rows)
    cal = ROOT / "late/calibration"
    dev = json.loads((cal / "session.json").read_bytes())
    if (
        info["device"] != "mps"
        or info["files"] != sources()
        or digest(raw) != info["sha256"]
        or len(rows) != 432
        or info["count"] != 432
        or info["splits"] != dev["splits"]
        or info["risks"] != certify()
        or any(
            info["versions"][k] != dev[k]
            for k in ("numpy", "torch", "pillow", "scipy", "python", "threads")
        )
        or min(info["warm_ns"], info["load_ns"]) <= 0
        or info["elapsed_ns"] < observed + info["load_ns"] + info["warm_ns"]
    ):
        raise ValueError("Invalid session")
    costs = {task: 0 for task in TASKS}
    for line in (cal / "paths.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        costs[row["task"]] += row["wall_ns"]
    integrity = audit(rows)
    summary, md = analyze(rows, costs)
    summary.update(
        integrity=integrity,
        overall=integrity["passed"] and summary["passed"],
        overall_legacy=integrity["passed"] and summary["passed_legacy"],
    )
    lines = [
        "",
        "## Integrity and GPU interaction",
        "",
        f"Integrity passed = {integrity['passed']}. Compared {integrity['matched_positions_checked']:,} overlapping correctness bits. "
        f"Conflicts = {len(integrity['conflicts'])}. First hits rejected = {len(integrity['first_hit_misses'])}. "
        f"Terminal misses = {len(integrity['terminal_misses'])}. See [full record](analysis.json) for any affected starts. "
        "Overlap counts include repeated checks of the same image. Equality of correctness is weaker than equality of all scores.",
        "",
        f"Joint decision including integrity, optimized controls = {summary['overall']}, legacy = {summary['overall_legacy']}.",
        "",
        "Each optimized decision reads one vector. Legacy reads twice per full check. These are explicit scoring readbacks from the code. They exclude the terminal audit and implicit device barriers. The counters cannot measure the duration of GPU stalls.",
        "",
        "| Task | Arm | Checks | Scoring reads | Called second look | Bypassed second look | Audit seconds |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    counts = {}
    for task in TASKS:
        counts[task] = {}
        for arm in ARMS:
            group = [r for r in rows if r["task"] == task and r["arm"] == arm]
            checks = [z for r in group for z in r["checks"]]
            reads = sum(len(z["stages"]) for z in checks) * (2 if arm == "legacy" else 1)
            second = (
                sum(z["images"] == 4096 or len(z["stages"]) == 3 for z in checks)
                if arm == "pair"
                else 0
            )
            skipped = (
                sum(z["images"] == 6000 and len(z["stages"]) == 2 for z in checks)
                if arm == "pair"
                else 0
            )
            audit_ns = sum(r["audit_ns"] for r in group)
            counts[task][arm] = dict(
                scoring_reads=reads, called=second, bypassed=skipped, audit_ns=audit_ns
            )
            lines.append(
                f"| {task} | {arm} | {len(checks)} | {reads} | {second} | {skipped} | {audit_ns / 1e9:.3f} |"
            )
    summary["interaction"] = counts
    lines += [
        "",
        f"Session {info['elapsed_ns'] / 1e9:.3f} s, loading {info['load_ns'] / 1e9:.3f} s and synthetic warm-up {info['warm_ns'] / 1e9:.3f} s. No overlap between attempts. The deployment clock excludes these shared expenses, receipt writing and the separate audit.",
        "",
        "The 1% risk bound applies separately to the first qualifying late-grid check for each screened start under independent uniform ordering and order-invariant predictions. No protection applies before monitoring begins. These short runs on fixed images do not establish faster optimizer updates, mature accuracy or performance on other devices.",
        "",
    ]
    return summary, md + "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=BASE / "results")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary, md = replay(args.input)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, text in [("analysis.json", encode(summary) + "\n"), ("REPORT.md", md)]:
        with (args.out / name).open("x") as f:
            f.write(text)
    print(
        "Integrity",
        summary["integrity"]["passed"],
        "primary",
        summary["overall"],
        "legacy",
        summary["overall_legacy"],
    )
