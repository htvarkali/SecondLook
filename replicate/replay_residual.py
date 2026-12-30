"""Audit the six-arm residual replication without training or loading data."""

import argparse
import json
from pathlib import Path

import numpy as np

import live
import read_audit as check
import read_stats
import stats_sync as stats
from run_residual import BASE, ROOT, frozen, policies

TASKS = ("noisy100", "tiny200")
ARMS = ("full", "fixed", "adaptive", "joint", "pair", "flexible")
CONTROLS = ("fixed", "pair", "flexible")
CONTRASTS = (
    [("joint", b) for b in ARMS if b != "joint"]
    + [(a, "full") for a in ARMS if a not in ("joint", "full")]
    + [("adaptive", b) for b in CONTROLS]
)


def roster():
    for i in range(36):
        for d in [0, 1] if i % 2 == 0 else [1, 0]:
            rng = np.random.Generator(np.random.PCG64(71100 + 100 * d + i // 6))
            p = rng.permutation(6)
            z = int(rng.permutation(6)[i % 6])
            yield (
                TASKS[d],
                731000 + 1000 * d + i,
                [ARMS[p[(z + j) % 6]] for j in (0, 1, -1, 2, -2, 3)],
            )


def audit(rows, choices):
    if len(rows) != 432:
        raise ValueError("Expected exactly 432 receipts")
    conflicts = []
    missed = []
    groups = {t: {a: [] for a in ARMS} for t in TASKS}
    comparisons = 0
    canonical = np.arange(6000)
    for i, (t, seed, names) in enumerate(roster()):
        perm = np.random.default_rng(seed + 600000).permutation(6000)
        coin = int(np.random.default_rng(seed + 700000).integers(2**32))
        seen = {}
        terminal = {}
        truncated = {}
        for a, r in zip(names, rows[i * 6 : i * 6 + 6], strict=True):
            policy = None
            if a != "full":
                rule = choices[t][a]
                policy = rule["other" if coin < rule["other_ticks"] else "safe"]
            end, bit, points = check._receipt(
                r, "residual", t, seed, a, policy, canonical if a == "full" else perm
            )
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
        if full["solved"]:
            for a in ARMS[1:]:
                if full["stop"] in truncated[a]:
                    missed.append([seed, a, full["stop"]])
    return groups, dict(
        passed=not conflicts,
        conflicts=conflicts,
        first_hit_misses=missed,
        matched_positions=comparisons,
    )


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
        samples = read_stats._resample(receipts, 36, 72100 + d)
        comp = {}
        for a, b in CONTRASTS:
            res = stats._compare(a, b, receipts, samples, 0)
            del res["with_calibration_savings_pct"], res["exploratory_positive"]
            res["outcomes"] = stats._outcomes(arms[a], arms[b])
            comp[a + " vs " + b] = res
        ref = comp["joint vs full"]
        gates = dict(
            integrity=audit_info["passed"],
            enough=totals["full"]["solves"] >= 18,
            fidelity=matches(ref["outcomes"]),
            positive=ref["positive_lower"],
            size=ref["at_least_five_pct"],
        )
        primary = all(gates.values())
        added = primary and all(
            matches(comp["joint vs " + b]["outcomes"]) and comp["joint vs " + b]["positive_lower"]
            for b in CONTROLS
        )
        cells[t] = dict(arms=totals, comparisons=comp, gates=gates, primary=primary, added=added)
    return dict(
        cells=cells,
        integrity=audit_info,
        primary=all(x["primary"] for x in cells.values()),
        added=all(x["added"] for x in cells.values()),
    )


def render(data):
    def fmt(x):
        return "undefined" if x is None else f"{x:.3f}"

    lines = [
        "# Fresh residual validation",
        "",
        f"Primary two-task speed criterion passed = {data['primary']}. Additional advantage over fixed-order controls passed = {data['added']}.",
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
                f"Primary passed = {cell['primary']}. Added value passed = {cell['added']}.",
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
                "| Contrast | Saved % | Lower | Upper | Undefined draws | Faster | Changed stops | Changed secondary |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for k, r in cell["comparisons"].items():
            ci = r["bootstrap"]
            low, high = (
                "-∞" if ci[name] is None else fmt(ci[name]) for name in ("lower_pct", "upper_pct")
            )
            lines.append(
                f"| {k} | {fmt(r['savings_pct'])} | {low} | {high} | {ci['invalid']} | {r['wins']} | {r['outcomes']['stop_changed']} | {r['outcomes']['secondary_changed']} |"
            )
    return "\n".join(lines) + "\n"


def replay(src):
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
    return analyze(*audit(rows, policies()))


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
