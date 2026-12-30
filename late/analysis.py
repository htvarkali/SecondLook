"""Paired accounting for the frozen late-validation experiment."""

import math
from statistics import median

import numpy as np

TASKS = ("noisy100", "tiny200")
ARMS = ("tail", "twin", "screen", "stride")
REFERENCES = ("average", "tail", "twin", "stride")
STARTS, HORIZON, PANEL = 16, 240, 2000
DRAWS, BOOT_SEED = 20_000, 80_123
ORDER_STATS = (250, 19_750)  # one-based, central 97.5%
MS = 1_000_000
CLOCKS = ("wall_ns", "setup_ns", "update_ns", "validation_ns")


def _validate(rows, calibration_ns):
    if set(calibration_ns) != set(TASKS) or any(
        type(x) is not int or x < 0 for x in calibration_ns.values()
    ):
        raise ValueError("Expected a nonnegative calibration cost in ns for each task")
    by_task = {
        task: {281000 + 1000 * i + j: {} for j in range(STARTS)} for i, task in enumerate(TASKS)
    }
    for row in rows:
        task, seed, arm = row["task"], row["seed"], row["arm"]
        if task not in by_task or type(seed) is not int or seed not in by_task[task]:
            raise ValueError("Unexpected task or seed")
        record = by_task[task][seed]
        if arm not in ARMS or arm in record:
            raise ValueError("Unexpected or repeated policy")
        for key in (*CLOCKS, "stop", "secondary", "images"):
            if type(row[key]) is not int or row[key] < 0:
                raise ValueError(f"Invalid {key}")
        if not row["wall_ns"] or sum(row[k] for k in CLOCKS[1:]) > row["wall_ns"]:
            raise ValueError("Overlapping or zero wall clocks")
        if type(row["solved"]) is not bool or row["stop"] not in range(10, HORIZON + 1, 10):
            raise ValueError("Invalid stopping decision")
        if not row["solved"] and row["stop"] != HORIZON:
            raise ValueError("Unsolved attempts must pay through the horizon")
        if row["secondary"] > PANEL or not isinstance(row["checks"], list):
            raise ValueError("Invalid secondary count or check list")
        record[arm] = row
    for records in by_task.values():
        if any(set(r) != set(ARMS) for r in records.values()):
            raise ValueError("Expected every policy for each of the 32 starts")
    return by_task


def _totals(rows, calibration):
    times = {key: sum(r[key] for r in rows) for key in CLOCKS}
    hits = [r for r in rows if r["solved"]]
    n = len(hits)
    return {
        **times,
        "solves": n,
        "ms_per_solve": times["wall_ns"] / (MS * n) if n else None,
        "with_calibration_ms_per_solve": (times["wall_ns"] + calibration) / (MS * n) if n else None,
        "images": sum(r["images"] for r in rows),
        "updates": sum(r["stop"] for r in rows),
        "checks": sum(len(r["checks"]) for r in rows),
        "secondary_all": sum(r["secondary"] for r in rows) / (PANEL * len(rows)),
        "secondary_solved": sum(r["secondary"] for r in hits) / (PANEL * n) if n else None,
    }


def _paired(candidate, reference):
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


def _savings(candidate, reference, extra=0):
    # Both receipts are doubled. Add one whole task calibration to each arm.
    wc, sc = map(sum, candidate)
    wr, sr = map(sum, reference)
    if not sc or not sr:
        return None
    den = (wr + 2 * extra) * sc
    return 100 * (den - (wc + 2 * extra) * sr) / den


def _bootstrap(candidate, reference):
    wc, sc = candidate
    wr, sr = reference
    valid = (sc > 0) & (sr > 0)
    values = np.full(len(sc), -np.inf)
    den = wr[valid] * sc[valid]
    num = den - wc[valid] * sr[valid]
    values[valid] = 100.0 * num / den
    order = [i - 1 for i in ORDER_STATS]
    low, high = np.partition(values, order)[order]
    return {
        "lower_pct": float(low) if math.isfinite(low) else None,
        "upper_pct": float(high) if math.isfinite(high) else None,
        "invalid": int((~valid).sum()),
        "both_zero": int(((sc == 0) & (sr == 0)).sum()),
        "screen_zero_only": int(((sc == 0) & (sr > 0)).sum()),
        "reference_zero_only": int(((sr == 0) & (sc > 0)).sum()),
    }


def _resample(receipts, seed):
    ix = np.random.Generator(np.random.PCG64(seed)).integers(STARTS, size=(DRAWS, STARTS))
    # Keep sums and cross products exact. Fall back to Python integers for
    # long synthetic clocks that would overflow a signed 64-bit product.
    largest = max(max(times) for times, _ in receipts.values())
    dtype = np.int64 if 2 * STARTS**2 * largest <= np.iinfo(np.int64).max else object
    return {
        arm: tuple(np.asarray(values, dtype=dtype)[ix].sum(axis=1) for values in pair)
        for arm, pair in receipts.items()
    }


def _cell(task, records, calibration):
    seeds = sorted(records)
    arms = {name: [records[s][name] for s in seeds] for name in ARMS}
    stats = {name: _totals(rows, calibration) for name, rows in arms.items()}
    # Doubling both quantities represents a mean reference without rounding
    # per-seed times. An outcome disagreement always blocks a positive verdict.
    receipts = {
        a: ([2 * r["wall_ns"] for r in rows], [2 * int(r["solved"]) for r in rows])
        for a, rows in arms.items()
    }
    receipts["average"] = tuple(
        [(u + v) // 2 for u, v in zip(x, y, strict=True)]
        for x, y in zip(receipts["tail"], receipts["twin"], strict=True)
    )
    boot_seed = BOOT_SEED + TASKS.index(task)
    samples = _resample(receipts, boot_seed)
    candidate = receipts["screen"]
    comparisons = {}
    for name in REFERENCES:
        ref = receipts[name]
        wr, sr = map(sum, ref)
        comparisons[name] = {
            "reference_ms_per_solve": wr / (MS * sr) if sr else None,
            "reference_with_calibration_ms_per_solve": (wr + 2 * calibration) / (MS * sr)
            if sr
            else None,
            "savings_pct": _savings(candidate, ref),
            "with_calibration_savings_pct": _savings(candidate, ref, calibration),
            "bootstrap": _bootstrap(samples["screen"], samples[name]),
            "median_delta_ms": median(
                (u - v) / (2 * MS) for u, v in zip(candidate[0], ref[0], strict=True)
            ),
            "paired": None if name == "average" else _paired(arms["screen"], arms[name]),
        }
    tail, twin = stats["tail"]["wall_ns"], stats["twin"]["wall_ns"]
    wc, sc = map(sum, candidate)
    wr, sr = map(sum, receipts["average"])
    lower = comparisons["average"]["bootstrap"]["lower_pct"]
    gate = {
        "at_least_five_pct": bool(sc and sr and 20 * wc * sr <= 19 * wr * sc),
        "positive_lower": lower is not None and lower > 0,
        "eight_tail_hits": stats["tail"]["solves"] >= 8,
        "matches_both_controls": all(
            comparisons[a]["paired"][field] == 0
            for a in ("tail", "twin")
            for field in ("lost", "gained", "stop_changed", "secondary_changed")
        ),
        "timing_control": 10 * abs(tail - twin) <= twin,
    }
    return {
        "task": task,
        "seeds": seeds,
        "bootstrap_seed": boot_seed,
        "calibration_ns": calibration,
        "arms": stats,
        "comparisons": comparisons,
        "vs_tail": {a: _paired(rows, arms["tail"]) for a, rows in arms.items()},
        "tail_over_twin_pct": 100 * (tail - twin) / twin,
        "gate": gate,
        "passed": all(gate.values()),
    }


def _fmt(x):
    return "—" if x is None else f"{x:,.3f}"


def _interval(bootstrap):
    def endpoint(x):
        return "−∞" if x is None else _fmt(x)

    return f"[{endpoint(bootstrap['lower_pct'])}, {endpoint(bootstrap['upper_pct'])}]"


def _table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "|---|" + "---:|" * (len(headers) - 1),
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ]


def _task_report(cell):
    task = cell["task"]
    stats, comp = cell["arms"], cell["comparisons"]
    failures = [k.replace("_", " ") for k, v in cell["gate"].items() if not v]
    lines = [
        f"## {task}",
        "",
        "**Timing and fidelity criteria met.**"
        if not failures
        else "**Criteria failed** · " + ", ".join(failures) + ".",
        "",
        (
            f"Total tail time relative to twin differed by {_fmt(cell['tail_over_twin_pct'])}%. "
            f"The sensitivity analysis adds {_fmt(cell['calibration_ns'] / MS)} ms to each 16-start arm. "
            "Wall time includes setup, training, validation and other timed work. "
            "The two accuracy columns give secondary accuracy on all starts and on solves."
        ),
        "",
    ]
    lines += _table(
        [
            "Arm",
            "Solves",
            "Wall ms",
            "Setup ms",
            "Update ms",
            "Validation ms",
            "ms/solve",
            "With calibration",
            "All %",
            "Solved %",
        ],
        [
            [
                a,
                v["solves"],
                *(_fmt(v[k] / MS) for k in CLOCKS),
                _fmt(v["ms_per_solve"]),
                _fmt(v["with_calibration_ms_per_solve"]),
                _fmt(100 * v["secondary_all"]),
                _fmt(100 * v["secondary_solved"] if v["solves"] else None),
            ]
            for a, v in stats.items()
        ],
    )
    lines += [
        "",
        *_table(
            ["Arm", "Updates", "Checks", "Images"],
            [[a, v["updates"], v["checks"], v["images"]] for a, v in stats.items()],
        ),
        "",
        "### Screen against each reference",
        "",
        (
            "Positive savings favor screen. Median Δ is screen minus reference wall time per start. "
            "Invalid counts retain all resamples with zero detections in either arm."
        ),
        "",
    ]
    lines += _table(
        [
            "Reference",
            "ms/solve",
            "Saved %",
            "97.5% interval",
            "Median Δ ms",
            "Invalid",
            "Saved % with calibration",
        ],
        [
            [
                name,
                _fmt(v["reference_ms_per_solve"]),
                _fmt(v["savings_pct"]),
                _interval(v["bootstrap"]),
                _fmt(v["median_delta_ms"]),
                v["bootstrap"]["invalid"],
                _fmt(v["with_calibration_savings_pct"]),
            ]
            for name, v in comp.items()
        ],
    )
    lines += [
        "",
        "### Paired outcomes",
        "",
        (
            "Lost and gained are unique successes of the second and first arms respectively. "
            "Delays, earlier hits and secondary Δ use common successes. Changed stops and changed secondary counts use all starts."
        ),
        "",
    ]
    pairs = [(a + " vs tail", v) for a, v in cell["vs_tail"].items() if a != "tail"]
    pairs += [("screen vs " + a, comp[a]["paired"]) for a in ("twin", "stride")]
    lines += _table(
        [
            "Pair",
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
    """Return a JSON-safe summary and Markdown. A separate integrity audit is required."""
    groups = _validate(rows, calibration_ns)
    cells = [_cell(task, records, calibration_ns[task]) for task, records in groups.items()]
    passed = sum(c["passed"] for c in cells)
    lines = [
        "# Timing late validation on two image tasks",
        "",
        (
            f"**{passed} of 2 tasks passed the timing and fidelity criteria.** "
            "The joint claim also requires a separate integrity audit. All failed starts count. "
            "The primary reference averages tail and twin times and detections within each seed. "
            "A disagreement in success, stop or secondary count with either control blocks a pass."
        ),
        "",
        (
            "Each task requires at least eight tail detections, at least 5% lower screen wall time per solve, "
            "a positive lower interval endpoint and an absolute deviation of total tail time divided by total twin time "
            "from one of at most 10%. Charging the same development cost once per arm is descriptive only."
        ),
        "",
        (
            "Time per solve divides total wall time by total detections. Savings are 100 × (1 − screen cost / reference cost). "
            "A dash means undefined. Each task uses 20,000 paired bootstrap draws of 16 starts. "
            "Undefined savings draws count as −∞. The central intervals use ordered values 250 and 19,750. "
            "The two primary intervals use a Bonferroni adjustment. All other comparisons are exploratory. "
            "The few starts, shared images and possible clock drift limit interpretation."
        ),
        "",
    ]
    for cell in cells:
        lines.extend(_task_report(cell))
        lines.append("")
    return {
        "passed": passed == len(cells),
        "cells": cells,
        "draws": DRAWS,
        "coverage": 0.975,
    }, "\n".join(lines)
