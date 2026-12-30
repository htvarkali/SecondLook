"""Paired timing and stopping comparisons for the six-arm synchronization study."""

import math
from statistics import median

import numpy as np

TASKS = ("noisy100", "tiny200")
ARMS = ("legacy", "fast", "twin", "one", "pair", "stride")
CONTRASTS = (
    ("pair", "average"),
    ("pair", "legacy"),
    ("pair", "fast"),
    ("pair", "twin"),
    ("pair", "one"),
    ("pair", "stride"),
    ("average", "legacy"),
    ("one", "average"),
    ("stride", "average"),
)
STARTS, HORIZON, PANEL = 36, 240, 2_000
DRAWS, BOOT_SEED = 20_000, 99_071
ORDER_STATS = (250, 19_750)
MS = 1_000_000


def _validate(rows, calibration_ns):
    if set(calibration_ns) != set(TASKS) or any(
        type(x) is not int or x < 0 for x in calibration_ns.values()
    ):
        raise ValueError("Expected a nonnegative calibration cost in ns for each task")
    data = {
        task: {391000 + 1000 * d + i: {} for i in range(STARTS)} for d, task in enumerate(TASKS)
    }
    for row in rows:
        key, seed, arm = row["task"], row["seed"], row["arm"]
        if key not in data or type(seed) is not int or seed not in data[key]:
            raise ValueError("Unexpected task or seed")
        group = data[key][seed]
        if arm not in ARMS or arm in group:
            raise ValueError("Unexpected or repeated arm")
        for field in ("wall_ns", "audit_ns", "stop", "secondary", "images"):
            if type(row[field]) is not int or row[field] < 0:
                raise ValueError(f"Invalid {field}")
        if not row["wall_ns"] or row["secondary"] > PANEL:
            raise ValueError("Invalid clock or secondary count")
        if type(row["solved"]) is not bool or row["stop"] not in range(10, HORIZON + 1, 10):
            raise ValueError("Invalid stopping decision")
        if not row["solved"] and row["stop"] != HORIZON:
            raise ValueError("Unsolved attempts must pay through the horizon")
        checks = row["checks"]
        if not isinstance(checks, list) or not checks or checks[-1]["step"] != row["stop"]:
            raise ValueError("Inconsistent check list")
        if row["images"] != sum(c["images"] for c in checks):
            raise ValueError("Image count mismatch")
        group[arm] = row
    if any(set(group) != set(ARMS) for task in data.values() for group in task.values()):
        raise ValueError("Expected every arm on each of the 72 starts")
    return data


def _totals(rows, calibration):
    wall = sum(r["wall_ns"] for r in rows)
    hits = [r for r in rows if r["solved"]]
    n = len(hits)
    return {
        "wall_ns": wall,
        "audit_ns": sum(r["audit_ns"] for r in rows),
        "solves": n,
        "ms_per_solve": wall / (MS * n) if n else None,
        "with_calibration_ms_per_solve": (wall + calibration) / (MS * n) if n else None,
        "images": sum(r["images"] for r in rows),
        "updates": sum(r["stop"] for r in rows),
        "checks": sum(len(r["checks"]) for r in rows),
        "secondary_total": sum(r["secondary"] for r in rows),
        "secondary_all": sum(r["secondary"] for r in rows) / (PANEL * len(rows)),
        "secondary_solved": sum(r["secondary"] for r in hits) / (PANEL * n) if n else None,
    }


def _outcomes(candidate, reference):
    pairs = list(zip(candidate, reference, strict=True))
    both = [(a, b) for a, b in pairs if a["solved"] and b["solved"]]
    return {
        "lost": sum(b["solved"] and not a["solved"] for a, b in pairs),
        "gained": sum(a["solved"] and not b["solved"] for a, b in pairs),
        "common": len(both),
        "delayed": sum(a["stop"] > b["stop"] for a, b in both),
        "earlier": sum(a["stop"] < b["stop"] for a, b in both),
        "stop_changed": sum(a["stop"] != b["stop"] for a, b in pairs),
        "secondary_changed": sum(a["secondary"] != b["secondary"] for a, b in pairs),
        "secondary_delta_pp": 100
        * sum(a["secondary"] - b["secondary"] for a, b in both)
        / (PANEL * len(both))
        if both
        else None,
    }


def _receipts(arms):
    # Double both time and hit units so a within-seed average is exact, even on
    # an odd nanosecond or if the two controls disagree (a gate failure).
    out = {
        a: ([2 * r["wall_ns"] for r in rows], [2 * int(r["solved"]) for r in rows])
        for a, rows in arms.items()
    }
    out["average"] = tuple(
        [(x + y) // 2 for x, y in zip(first, second, strict=True)]
        for first, second in zip(out["fast"], out["twin"], strict=True)
    )
    return out


def _resample(receipts, seed):
    ix = np.random.Generator(np.random.PCG64(seed)).integers(STARTS, size=(DRAWS, STARTS))
    # The largest cross product is bounded by 2 * STARTS^2 * max(doubled clock).
    largest = max(max(times) for times, _ in receipts.values())
    dtype = np.int64 if 2 * STARTS**2 * largest <= np.iinfo(np.int64).max else object
    return {
        arm: tuple(np.asarray(values, dtype=dtype)[ix].sum(axis=1) for values in pair)
        for arm, pair in receipts.items()
    }


def _bootstrap(candidate, reference):
    wc, sc = candidate
    wr, sr = reference
    valid = (sc > 0) & (sr > 0)
    values = np.full(len(sc), -np.inf)
    den = wr[valid] * sc[valid]
    values[valid] = 100.0 * (den - wc[valid] * sr[valid]) / den
    ranks = [i - 1 for i in ORDER_STATS]
    low, high = np.partition(values, ranks)[ranks]
    return {
        "lower_pct": float(low) if math.isfinite(low) else None,
        "upper_pct": float(high) if math.isfinite(high) else None,
        "invalid": int((~valid).sum()),
        "both_zero": int(((sc == 0) & (sr == 0)).sum()),
        "candidate_zero_only": int(((sc == 0) & (sr > 0)).sum()),
        "reference_zero_only": int(((sr == 0) & (sc > 0)).sum()),
    }


def _compare(a, b, receipts, samples, calibration):
    wc, sc = map(sum, receipts[a])
    wr, sr = map(sum, receipts[b])

    def savings(extra):
        if not sc or not sr:
            return None
        den = (wr + 2 * extra) * sc
        return 100 * (den - (wc + 2 * extra) * sr) / den

    delta = [u - v for u, v in zip(receipts[a][0], receipts[b][0], strict=True)]
    boot = _bootstrap(samples[a], samples[b])
    positive_lower = boot["lower_pct"] is not None and boot["lower_pct"] > 0
    return {
        "candidate_ms_per_solve": wc / (MS * sc) if sc else None,
        "reference_ms_per_solve": wr / (MS * sr) if sr else None,
        "savings_pct": savings(0),
        "with_calibration_savings_pct": savings(calibration),
        "bootstrap": boot,
        "median_delta_ms": median(delta) / (2 * MS),
        "wins": sum(x < 0 for x in delta),
        "ties": sum(x == 0 for x in delta),
        "positive_lower": positive_lower,
        "exploratory_positive": bool(sc and sr and wc * sr < wr * sc and positive_lower),
        "at_least_five_pct": bool(sc and sr and 20 * wc * sr <= 19 * wr * sc),
    }


def _cell(task, records, calibration):
    seeds = sorted(records)
    arms = {name: [records[s][name] for s in seeds] for name in ARMS}
    totals = {name: _totals(rows, calibration) for name, rows in arms.items()}
    receipts = _receipts(arms)
    boot_seed = BOOT_SEED + TASKS.index(task)
    samples = _resample(receipts, boot_seed)
    comp = {f"{a} vs {b}": _compare(a, b, receipts, samples, calibration) for a, b in CONTRASTS}
    outcomes = {a: _outcomes(arms[a], arms["fast"]) for a in ARMS if a != "fast"}
    fast, twin = totals["fast"]["wall_ns"], totals["twin"]["wall_ns"]
    fidelity = all(
        outcomes[name][key] == 0
        for name in ("twin", "legacy", "pair")
        for key in ("lost", "gained", "stop_changed", "secondary_changed")
    )
    gates = {}
    for ref in ("average", "legacy"):
        contrast = comp[f"pair vs {ref}"]
        gates[ref] = {
            "at_least_five_pct": contrast["at_least_five_pct"],
            "positive_lower": contrast["positive_lower"],
            "at_least_18_control_hits": sum(receipts[ref][1]) >= 36,
            "matched_outcomes": fidelity,
            "timing_control": 10 * abs(fast - twin) <= twin,
        }
    return {
        "task": task,
        "seeds": seeds,
        "bootstrap_seed": boot_seed,
        "calibration_ns": calibration,
        "arms": totals,
        "comparisons": comp,
        "vs_fast": outcomes,
        "pair_outcomes": {
            b: _outcomes(arms["pair"], arms[b]) for b in ("legacy", "twin", "one", "stride")
        },
        "fast_over_twin_pct": 100 * (fast - twin) / twin,
        "gates": gates,
        "passed": all(gates["average"].values()),
        "passed_legacy": all(gates["legacy"].values()),
    }


def _fmt(x):
    return "—" if x is None else f"{x:,.3f}"


def _interval(boot):
    ends = [boot["lower_pct"], boot["upper_pct"]]
    return "[" + ", ".join("−∞" if x is None else _fmt(x) for x in ends) + "]"


def _table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "|---|" + "---:|" * (len(headers) - 1),
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ]


def _report(cell):
    stats = cell["arms"]
    lines = [
        f"## {cell['task']}",
        "",
        f"Fast wall time divided by twin wall time differed from one by {_fmt(cell['fast_over_twin_pct'])}%. "
        f"Calibration sensitivity charges {_fmt(cell['calibration_ns'] / MS)} ms once to each 36-start total.",
        "",
    ]
    for key, label in [("average", "Optimized average"), ("legacy", "Legacy")]:
        failures = [k.replace("_", " ") for k, ok in cell["gates"][key].items() if not ok]
        lines += [
            f"- **{label}** "
            + ("passed." if not failures else "failed on " + ", ".join(failures) + ".")
        ]
    lines += [
        "",
        "### Cost and secondary accuracy",
        "",
        *_table(
            ["Arm", "Hits", "Wall ms", "Audit ms", "ms/hit", "With calibration", "All %", "Hit %"],
            [
                [
                    name,
                    v["solves"],
                    _fmt(v["wall_ns"] / MS),
                    _fmt(v["audit_ns"] / MS),
                    _fmt(v["ms_per_solve"]),
                    _fmt(v["with_calibration_ms_per_solve"]),
                    _fmt(100 * v["secondary_all"]),
                    _fmt(100 * v["secondary_solved"] if v["solves"] else None),
                ]
                for name, v in stats.items()
            ],
        ),
        "",
        *_table(
            ["Arm", "Updates", "Checks", "Validation images", "Secondary correct"],
            [
                [name, v["updates"], v["checks"], v["images"], v["secondary_total"]]
                for name, v in stats.items()
            ],
        ),
        "",
        "### Paired timing",
        "",
        *_table(
            [
                "Contrast",
                "First ms/hit",
                "Second ms/hit",
                "Saved %",
                "97.5% interval",
                "Invalid",
                "Median Δ ms",
                "Wins",
                "Ties",
                "Saved % with calibration",
                "Positive signal",
            ],
            [
                [
                    name,
                    _fmt(v["candidate_ms_per_solve"]),
                    _fmt(v["reference_ms_per_solve"]),
                    _fmt(v["savings_pct"]),
                    _interval(v["bootstrap"]),
                    v["bootstrap"]["invalid"],
                    _fmt(v["median_delta_ms"]),
                    v["wins"],
                    v["ties"],
                    _fmt(v["with_calibration_savings_pct"]),
                    "yes" if v["exploratory_positive"] else "no",
                ]
                for name, v in cell["comparisons"].items()
            ],
        ),
        "",
        "### Paired outcomes",
        "",
    ]
    pairs = [(a + " vs fast", v) for a, v in cell["vs_fast"].items()]
    pairs += [("pair vs " + b, v) for b, v in cell["pair_outcomes"].items()]
    lines += _table(
        [
            "Contrast",
            "Lost",
            "Gained",
            "Common",
            "Delayed",
            "Earlier",
            "Stops changed",
            "Secondary changed",
            "Secondary Δ pp",
        ],
        [
            [
                name,
                *(
                    v[k]
                    for k in (
                        "lost",
                        "gained",
                        "common",
                        "delayed",
                        "earlier",
                        "stop_changed",
                        "secondary_changed",
                    )
                ),
                _fmt(v["secondary_delta_pp"]),
            ]
            for name, v in pairs
        ],
    )
    return lines


def analyze(rows, calibration_ns):
    """Produce JSON-safe timing results and Markdown. An independent audit is mandatory."""
    groups = _validate(rows, calibration_ns)
    cells = [_cell(task, group, calibration_ns[task]) for task, group in groups.items()]
    summary = {
        "passed": all(c["passed"] for c in cells),
        "passed_legacy": all(c["passed_legacy"] for c in cells),
        "cells": cells,
        "draws": DRAWS,
        "coverage": 0.975,
        "ranks": list(ORDER_STATS),
    }
    lines = [
        "# Timing validation with fewer GPU waits",
        "",
        f"**Both tasks against the optimized average — {'pass' if summary['passed'] else 'fail'}.** "
        f"**Both tasks against legacy — {'pass' if summary['passed_legacy'] else 'fail'}.** "
        "These are timing and fidelity decisions. Each claim also requires the separate integrity audit.",
        "",
        "Pair is the proposed screen. The primary reference averages fast and twin wall times and hits within each seed. "
        "Legacy is a separate benchmark. Each gate requires at least 18 reference hits, at least 5% observed savings, a positive lower endpoint, "
        "and a fast/twin time ratio within 10% of one. Pair, fast, twin and legacy must match on hit, stopping step and secondary count on all starts. "
        "One and stride are exploratory alternatives.",
        "",
        "Time per hit charges every attempt, including failures through step 240. The audit clock is separate. Calibration sensitivity excludes incremental search and development costs. "
        "All % and Hit % give secondary accuracy on all starts and on successful starts. A dash denotes an undefined estimate. "
        "Savings are 100 × (1 − first cost per hit / second cost per hit). Median Δ is first minus second wall time per start. "
        "Wins count strictly faster starts. A positive signal requires positive savings and a positive lower endpoint only and is exploratory.",
        "",
        "Each task uses 20,000 paired PCG64 resamples of 36 sorted seeds, common to all contrasts, with seeds 99071 and 99072 in display order. "
        "Undefined draws count as −∞. Nominal descriptive 97.5% intervals use one-based ranks 250 and 19,750. "
        "They do not give simultaneous coverage across all comparisons. Fixed data, device variation and shared conditions limit interpretation.",
        "",
        "Lost hits belong only to the second arm and gained hits only to the first. Delays, earlier detections and secondary differences "
        "in percentage points use common hits. Changed stops and changed secondary counts use all starts.",
        "",
    ]
    for cell in cells:
        lines.extend(_report(cell))
        lines.append("")
    return summary, "\n".join(lines)
