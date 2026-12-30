"""Offline paired analysis. Recompute exact decisions from bits and regenerate changing orders."""

import argparse
import json
from math import comb
from pathlib import Path

import live
import numpy as np
import read_audit as audit_lib
import read_stats
import stats_sync as stats
from check_sync import CHECK_KEYS, RULES, N, _integers, _packed, _require, _unpack
from read_audit import FIELDS, SIZES
from run_plain import BASE, ROOT, frozen, policies

TASKS = ("noisy100", "tiny200")
ARMS = ("full", "packed", "fixed", "flat", "fresh", "history")
CONTRASTS = (
    [("packed", "full")]
    + [(a, b) for a in ARMS[2:] for b in ("full", "packed")]
    + [("history", b) for b in ("fresh", "fixed")]
    + [("packed", "flat")]
)


def roster():
    for i in range(36):
        for d in [0, 1] if i % 2 == 0 else [1, 0]:
            rng = np.random.Generator(np.random.PCG64(82100 + 100 * d + i // 6))
            p = rng.permutation(6)
            z = int(rng.permutation(6)[i % 6])
            yield (
                TASKS[d],
                841000 + 1000 * d + i,
                [ARMS[p[(z + j) % 6]] for j in (0, 1, -1, 2, -2, 3)],
            )


def verify(row, task, seed, arm, table):
    _require(isinstance(row, dict) and row.keys() == FIELDS, "Invalid receipt fields")
    _integers(row, ("wall_ns", "audit_ns", "seed", "stop", "images", "secondary", "final_correct"))
    actual = row["model"], row["task"], row["seed"], row["arm"]
    _require(actual == ("plain", task, seed, arm), "Wrong roster")
    _require(row["wall_ns"] > 0 and row["audit_ns"] > 0, "Invalid clock")
    _require(type(row["solved"]) is bool and 0 <= row["secondary"] <= 2000, "Invalid outcome")
    weights = _packed(row["weights"], 256)
    final = _unpack(row["final_bits"], N)
    _require(row["final_correct"] == int(final.sum()), "Invalid terminal count")
    start, target = RULES[task][:2]
    steps = range(start, 241, 10)
    checks = row["checks"]
    _require(isinstance(checks, list) and 0 < len(checks) <= len(steps), "Invalid check list")
    _require(
        row["stop"] == steps[len(checks) - 1] and (row["solved"] or row["stop"] == 240),
        "Wrong stop",
    )
    records = {}
    rng = np.random.Generator(np.random.PCG64(seed + 600000))
    order = np.arange(N) if arm in ("full", "packed", "flat") else rng.permutation(N)
    previous = None
    for i, check in enumerate(checks):
        _require(isinstance(check, dict) and check.keys() == CHECK_KEYS, "Invalid check fields")
        _integers(check, ("step", "images", "count"))
        n = check["images"]
        _require(
            check["step"] == steps[i] and (n == N or n in SIZES[1:]), "Invalid schedule or size"
        )
        bits = _unpack(check["bits"], n)
        if i and arm in ("history", "fresh"):
            order = rng.permutation(N)
            if arm == "history":
                # Construct independently by prioritizing known IDs in the new permutation.
                order = np.concatenate([previous, order[~np.isin(order, previous)]])
        if arm in ("history", "fresh"):
            _require(n in (3584, N), "Unexpected first look")
            first = int(bits[:3584].sum())
            size = target if arm == "history" and i else 0
            c = int(bits[:size].sum())
            # Verify the decision independently using the lower tail, including the equality case.
            x = first - c
            limit = target - c
            copies = sum(
                comb(3584 - size, j) * comb(2416, limit - j) for j in range(min(x, limit) + 1)
            )
            reject = 100 * copies <= comb(N - size, limit)
            _require((n == 3584) == reject, "Incorrect reject decision")
            stages = [first] if reject else [first, int(bits.sum())]
            previous = order[:n][bits != 0]
        else:
            stages = audit_lib._stages(table, target, bits)
        _require(
            isinstance(check["stages"], list)
            and all(type(x) is int for x in check["stages"])
            and check["stages"] == stages
            and check["count"] == stages[-1],
            "Invalid cumulative counts",
        )
        hit = n == N and stages[-1] >= target
        _require(hit == (i + 1 == len(checks) and row["solved"]), "Incorrect hit or stop")
        records[steps[i]] = (order[:n], bits)
    _require(sum(check["images"] for check in checks) == row["images"], "Image count mismatch")
    return (weights, row["secondary"], final.tobytes()), final, records


def audit(rows, choices):
    if len(rows) != 432:
        raise ValueError("Expected exactly 432 receipts")
    conflicts = []
    missed = []
    groups = {t: {a: [] for a in ARMS} for t in TASKS}
    comparisons = 0
    canonical = np.arange(6000)
    for i, (t, seed, names) in enumerate(roster()):
        coin = int(np.random.default_rng(seed + 700000).integers(2**32))
        seen = {}
        terminal = {}
        truncated = {}
        for a, r in zip(names, rows[i * 6 : i * 6 + 6], strict=True):
            policy = None
            if a == "fixed":
                rule = choices[t][a]
                policy = rule["other" if coin < rule["other_ticks"] else "safe"]
            end, bit, points = verify(r, t, seed, a, policy)
            groups[t][a].append(r)
            stop = r["stop"]
            if end != terminal.setdefault(stop, end):
                conflicts.append([seed, a, stop, "terminal"])
            truncated[a] = {k for k, (ids, _) in points.items() if len(ids) < 6000}
            for step, (ids, bits) in [*points.items(), (stop, (canonical, bit))]:
                v = seen.setdefault(step, np.full(6000, -1, dtype=np.int8))
                prev = v[ids]
                mask = prev != -1
                comparisons += int(mask.sum())
                if np.any(prev[mask] != bits[mask]):
                    conflicts.append([seed, a, step, "predictions"])
                v[ids[~mask]] = bits[~mask]

        full = groups[t]["full"][-1]
        packed = groups[t]["packed"][-1]
        flat = groups[t]["flat"][-1]
        if (full["stop"], full["solved"]) != (flat["stop"], flat["solved"]):
            conflicts.append([seed, "flat", flat["stop"], "trajectory"])
        if (full["stop"], full["solved"]) != (packed["stop"], packed["solved"]):
            conflicts.append([seed, "packed", packed["stop"], "trajectory"])
        if full["solved"]:
            for a in ARMS[2:]:
                if full["stop"] in truncated[a]:
                    missed.append([seed, a, full["stop"]])
    return groups, {
        "passed": not conflicts,
        "conflicts": conflicts,
        "first_hit_misses": missed,
        "matched_positions": comparisons,
    }


def matches(outcomes):
    return all(outcomes[k] == 0 for k in ("lost", "gained", "stop_changed", "secondary_changed"))


def analyze(groups, audit_info):
    cells = {}
    for d, t in enumerate(TASKS):
        arms = groups[t]
        totals = {}
        receipts = {}
        for a, r in arms.items():
            totals[a] = stats._totals(r, 0)
            del totals[a]["with_calibration_ms_per_solve"]
            totals[a]["reads"] = sum(len(z["stages"]) for x in r for z in x["checks"])
            receipts[a] = [x["wall_ns"] * 2 for x in r], [int(x["solved"]) * 2 for x in r]
        samples = read_stats._resample(receipts, 36, 83100 + d)
        comp = {}
        for a, b in CONTRASTS:
            res = stats._compare(a, b, receipts, samples, 0)
            del res["with_calibration_savings_pct"], res["exploratory_positive"]
            res["outcomes"] = stats._outcomes(arms[a], arms[b])
            comp[a + " vs " + b] = res

        gates = {}
        for name in ("packed vs full", "history vs packed", "history vs full"):
            ref = comp[name]
            gates[name] = {
                "integrity": audit_info["passed"],
                "enough": totals["full"]["solves"] >= 18,
                "fidelity": matches(ref["outcomes"]),
                "positive": ref["positive_lower"],
                "size": ref["at_least_five_pct"],
            }
        primary = all(gates["packed vs full"].values())
        added = all(all(g.values()) for g in gates.values())
        cells[t] = {
            "arms": totals,
            "comparisons": comp,
            "gates": gates,
            "primary": primary,
            "added": added,
        }
    return {
        "cells": cells,
        "integrity": audit_info,
        "primary": all(x["primary"] for x in cells.values()),
        "added": all(x["added"] for x in cells.values()),
    }


def render(data):
    def fmt(x):
        return "undefined" if x is None else f"{x:.3f}"

    lines = [
        "# Packed updates and conditional validation on the plain CNN",
        "",
        f"Both tasks passed for packed full versus stock full = {data['primary']}. History also passed against packed full and stock full = {data['added']}.",
        "",
        f"Integrity passed = {data['integrity']['passed']}. Overlapping positions checked = {data['integrity']['matched_positions']}. First-hit misses = {len(data['integrity']['first_hit_misses'])}.",
        "",
        "[Design](../PROTOCOL.md) · [Exact summary and matching outcomes](analysis.json) · [Receipts](attempts.jsonl)",
        "",
        "All failures count toward wall time. Positive percentages favor the first policy. Undefined resamples count as negative infinity. The intervals are pointwise 97.5% paired bootstrap ranges. Only the prespecified conjunctions support the two claims. This one-device comparison cannot establish performance at mature targets or on new data.",
    ]
    for t, cell in data["cells"].items():
        lines.extend(
            [
                "",
                f"## {t}",
                "",
                f"Packed passed = {cell['primary']}. Added history passed = {cell['added']}.",
                "",
                "| Arm | Hits / 36 | Wall ms | ms per hit | Audit ms | Images | Reads | Updates | Secondary % |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for a, r in cell["arms"].items():
            lines.append(
                f"| {a} | {r['solves']} | {fmt(r['wall_ns'] / 1e6)} | {fmt(r['ms_per_solve'])} | {fmt(r['audit_ns'] / 1e6)} | {r['images']} | {r['reads']} | {r['updates']} | {fmt(100 * r['secondary_all'])} |"
            )
        lines.extend(
            [
                "",
                "| Contrast | Saved % | Lower | Upper | Undefined draws | Faster | Lost | Gained | Changed stops | Changed secondary |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for k, r in cell["comparisons"].items():
            ci = r["bootstrap"]
            low, high = (
                "-∞" if ci[name] is None else fmt(ci[name]) for name in ("lower_pct", "upper_pct")
            )
            lines.append(
                f"| {k} | {fmt(r['savings_pct'])} | {low} | {high} | {ci['invalid']} | {r['wins']} | {r['outcomes']['lost']} | {r['outcomes']['gained']} | {r['outcomes']['stop_changed']} | {r['outcomes']['secondary_changed']} |"
            )
    return "\n".join(lines) + "\n"


def load_rows(src):
    meta = json.loads((src / "session.json").read_bytes())
    raw = (src / "attempts.jsonl").read_bytes()
    rows = [json.loads(s) for s in raw.splitlines()]
    cal = json.loads((ROOT / "late/calibration/session.json").read_bytes())
    expected = {k: cal[k] for k in ("torch", "numpy", "scipy", "python", "pillow", "threads")}
    if (
        meta["files"] != frozen()
        or live.digest(raw) != meta["sha256"]
        or meta["count"] != 432
        or meta["device"] != "mps"
        or meta["versions"] != expected
        or meta["splits"] != cal["splits"]
        or min(meta["warm_ns"], meta["load_ns"]) <= 0
        or meta["elapsed_ns"]
        < meta["warm_ns"] + meta["load_ns"] + sum(x["wall_ns"] + x["audit_ns"] for x in rows)
    ):
        raise ValueError("Invalid session")
    return rows


def replay(src):
    return analyze(*audit(load_rows(src), policies()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=BASE / "results")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = replay(args.input)
    args.out.mkdir(exist_ok=False)
    for name, content in [
        ("REPORT.md", render(result)),
        ("analysis.json", live.encode(result) + "\n"),
    ]:
        with (args.out / name).open("x") as f:
            f.write(content)
    print(
        "Integrity",
        result["integrity"]["passed"],
        "primary",
        result["primary"],
        "added",
        result["added"],
    )
