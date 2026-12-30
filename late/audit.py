"""Reconstruct both policy fits and all primary decisions without training or data downloads."""

import argparse
import json
from pathlib import Path
from analysis import analyze
from live import ROOT, TASKS, digest, encode, fit_paths, sources
from verify import audit

CAL = ROOT / "late/calibration"
RESULTS = ROOT / "late/results"


def receipt(folder, phase):
    dev = phase == "develop"
    meta = json.loads((folder / "session.json").read_bytes())
    data = (folder / ("paths.jsonl" if dev else "attempts.jsonl")).read_bytes()
    rows = [json.loads(s) for s in data.splitlines()]
    if (
        meta["phase"] != phase
        or meta["files"] != sources(phase)
        or meta["sha256"] != digest(data)
        or meta["count"] != len(rows)
        or len(rows) != (12 if dev else 128)
        or meta["device"] != "mps"
        or set(meta["splits"]) != set(TASKS)
        or meta["threads"] != 1
        or any(type(x["wall_ns"]) is not int or x["wall_ns"] <= 0 for x in rows)
        or sum(x["wall_ns"] for x in rows) + sum(meta[k] for k in ("warm_ns", "fit_ns", "load_ns"))
        > meta["elapsed_ns"]
    ):
        raise ValueError(f"Invalid {phase} session or receipt")
    return meta, rows


def calibration():
    dev, paths = receipt(CAL, "develop")
    policies = fit_paths(paths)
    if not policies == dev["policies"] == json.loads((CAL / "policy.json").read_bytes()):
        raise ValueError("Fitted policy mismatch")
    return (
        dev,
        policies,
        {task: sum(x["wall_ns"] for x in paths if x["task"] == task) for task in TASKS},
    )


def report(folder):
    dev, policies, costs = calibration()
    run, rows = receipt(folder, "test")
    for key in (
        "policies",
        "splits",
        "device",
        "python",
        "torch",
        "threads",
        "numpy",
        "scipy",
        "pillow",
    ):
        if run[key] != dev[key]:
            raise ValueError(f"Session mismatch for {key}")
    checks = audit(rows, policies)
    result, md = analyze(rows, costs)
    result.update(audit=checks, overall=checks["passed"] and result["passed"])
    lines = [
        "",
        "## Joint decision and integrity",
        "",
        f"**Joint decision under the [protocol](../PROTOCOL.md) — {'pass' if result['overall'] else 'fail'}.** "
        f"Compared {checks['matched_positions_checked']:,} overlapping correctness indicators. "
        f"Found {len(checks['conflicts'])} conflicts and {len(checks['terminal_misses'])} terminal screen misses. "
        "Repeated comparisons include end-of-run audits. They are neither independent samples nor a comparison of every model logit.",
        "",
        "## Frozen settings",
        "",
        "| Task | Target out of 6,000 | First step | Prefix | Reject at or below |",
        "|---|---:|---:|---:|---:|",
    ]
    for task, p in policies.items():
        lines.append(f"| {task} | {p['target']} | {p['start']} | {p['prefix']} | {p['cutoff']} |")
    lines += [
        "",
        "## Shared expenses",
        "",
        "| Phase | Session s | Load s | Warm-up s | Fit s |",
        "|---|---:|---:|---:|---:|",
    ]
    for phase in (dev, run):
        lines.append(
            "| "
            + phase["phase"]
            + " | "
            + " | ".join(
                f"{phase[k + '_ns'] / 1e9:.5f}" for k in ("elapsed", "load", "warm", "fit")
            )
            + " |"
        )
    lines += [
        "",
        "The development fit includes prefix search. Charge the entire displayed fit time separately to screening as a conservative incremental cost across the two tasks. The session clock also includes extra integrity checks and writing raw observations. Only timed attempts enter the primary ratio.",
        "",
        "## Interpretation limits",
        "",
        "The 1% risk limit is per first qualifying late-grid check under fixed order-invariant predictions. It gives no simultaneous 1% guarantee over 32 seeds. Earlier hits before monitoring starts remain unobserved. Stride can skip checks. All claims concern monitoring small, low targets for one CNN and device on fixed image panels. Neither faster optimization nor equal final test quality follows.",
        "",
    ]
    return result, md + "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result, md = report(args.input)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in [("analysis.json", encode(result) + "\n"), ("REPORT.md", md)]:
        with (args.out / name).open("x") as out:
            out.write(value)
    print("Joint decision", result["overall"])
