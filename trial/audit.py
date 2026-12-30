"""Validate all stored stopping decisions, shared predictions and cost accounts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze import analyze
from live import EXPECTED, LOOKS, N, check_sources, encode, orders, roster, schedule

HERE = Path(__file__).resolve().parent


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def unpack(word, n):
    raw = bytes.fromhex(word)
    require(len(raw) * 8 == n, "Packed decisions have unexpected length")
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="big")


def receipt(row, key):
    task, model, seed, arm = key
    require(key == tuple(row[x] for x in ("task", "model", "seed", "arm")), "Off-plan receipt")
    target = 2400 if task == "cifar10" else 640
    require(
        row["target"] == target
        and 0 <= row["secondary"] <= 2000
        and len(bytes.fromhex(row["weights"])) == 32,
        "Bad endpoint",
    )
    for key in ("setup_ns", "validation_ns", "update_ns", "wall_ns", "audit_ns"):
        require(type(row[key]) is int and row[key] > 0, "Bad clock")
    checks = row["checks"]
    require(
        row["setup_ns"] + row["update_ns"] + row["validation_ns"] <= row["wall_ns"]
        and sum(z["ns"] for z in checks) == row["validation_ns"]
        and sum(z["images"] for z in checks) == row["images"],
        "Clock or work mismatch",
    )
    grid = schedule(task, model, arm)
    bank, slot = orders(seed, arm)
    looks = [] if bank is None else ([1024] if arm == "one" else list(LOOKS))
    cuts = [] if bank is None else EXPECTED[target][0 if arm == "one" else 1]
    full = unpack(row["final_bits"], N)
    require(int(full.sum()) == row["final_correct"], "Bad terminal count")
    verify = []
    require(0 < len(checks) <= len(grid), "Off-grid")
    for i, z in enumerate(checks):
        j = grid[i]
        require(z["step"] == j * 10 and z["images"] in [*looks, N] and z["ns"] > 0, "Bad check")
        values = unpack(z["bits"], z["images"])
        stages = []
        for k, t in enumerate([*looks, N]):
            count = int(values[:t].sum())
            stages.append(count)
            if t == N or count <= cuts[k]:
                require(z["images"] == t, "Premature or delayed stage exit")
                break
        require(z["stages"] == stages and z["count"] == stages[-1], "Bad staged count")
        passed = z["images"] == N and z["count"] >= target
        require(passed == (i == len(checks) - 1 and row["solved"]), "Success at wrong time")
        ids = np.arange(N) if bank is None else bank[slot[j - 1]]
        verify.append((j, ids[: z["images"]], values))
    require(
        row["stop"] == 10 * verify[-1][0] and (row["solved"] or row["stop"] == 160), "Wrong stop"
    )
    return full, verify


def audit(rows):
    require(len(rows) == 512, "Incomplete cohort")
    issues = []
    terminal_misses = []
    compared = 0
    for pos in range(0, len(rows), 8):
        group = rows[pos : pos + 8]
        expected = list(roster())[pos : pos + 8]
        terminal = {}
        observations = {}
        dense = next(r for r in group if r["arm"] == "dense")
        for r, key in zip(group, expected, strict=True):
            full, items = receipt(r, key)
            tag = [r["seed"], r["arm"]]
            endpoint = (r["weights"], r["secondary"], r["final_bits"])
            if endpoint != terminal.setdefault(r["stop"], endpoint):
                issues.append([*tag, "nonidentical endpoint"])
            qualifies = r["final_correct"] >= r["target"]
            if r["checks"][-1]["images"] == N:
                if qualifies != r["solved"]:
                    issues.append([*tag, "canonical terminal disagreement"])
            elif qualifies:
                # A true miss on the last look is a loss, even with identical predictions.
                terminal_misses.append(tag)
            if r["arm"] == "twin" and (dense["solved"], dense["stop"]) != (r["solved"], r["stop"]):
                issues.append([*tag, "twin changed outcome"])
            for step, ids, values in items:
                seen = observations.setdefault(step, np.full(N, -1, dtype=int))
                if step * 10 == r["stop"]:
                    if np.any((seen != -1) & (seen != full)):
                        issues.append([*tag, step, "terminal conflicts with previous observations"])
                    seen[:] = full
                active = seen[ids] != -1
                compared += int(active.sum())
                if np.any(active & (seen[ids] != values)):
                    issues.append([*tag, step, "prediction mismatch"])
                seen[ids] = values
    return dict(
        passed=not issues,
        conflicts=issues,
        terminal_screen_misses=terminal_misses,
        matched_positions_checked=compared,
    )


def render(folder, dest):
    meta = json.loads((folder / "run.json").read_bytes())
    end = json.loads((folder / "done.json").read_bytes())
    raw = (folder / "attempts.jsonl").read_bytes()
    require(
        hashlib.sha256(raw).hexdigest() == end["sha256"] and end["count"] == 512, "Archive mismatch"
    )
    require(meta["sources"] == check_sources(), "Source drift")
    rows = [json.loads(x) for x in raw.splitlines()]
    result = audit(rows)
    summary, text = analyze(rows)
    summary["integrity"] = result
    summary["overall"] = summary["passed"] and result["passed"]
    wall = sum(r["wall_ns"] for r in rows) / 1e9
    extra = sum(r["audit_ns"] for r in rows) / 1e9
    text += f"""
## Integrity and scope

**Overall gate {"passed" if summary["overall"] else "failed"}.** Across 512 attempts, the audit checked {result["matched_positions_checked"]:,} positions against other predictions or canonical terminal evaluations. It flagged {len(result["conflicts"])} discrepancies. A screening prefix rejected a qualifying terminal checkpoint in {len(result["terminal_screen_misses"])} attempts. Those attempts remain charged failures. An early rejection with consistent predictions is a screen miss, distinct from an integrity conflict. See [the full summary](analysis.json). The audit includes equal-stop parameters and secondary counts. It cannot verify every unobserved prediction or reconstruct a physical clock.

The run took {end["benchmark_ns"] / 1e9:.3f} s including data loading ({meta["load_ns"] / 1e9:.3f} s), synthetic warm-up ({meta["warm_ns"] / 1e9:.3f} s), timed attempts ({wall:.3f} s), separate endpoint audits ({extra:.3f} s) and recording overhead. The device was {meta["device"].upper()} on {meta["machine"]} with PyTorch {meta["torch"]}. This intentionally validation-heavy workload uses 8,000 validation images and 3,200 training images. Results do not imply that optimizer updates were faster or that a new workload will benefit.

[Protocol](../PROTOCOL.md) · [Methods and limitations](../README.md) · [Raw attempts](attempts.jsonl) · [Environment](run.json)
"""
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "REPORT.md").write_text(text)
    (dest / "analysis.json").write_text(encode(summary) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render(args.input, args.out)
