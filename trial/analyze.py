"""Paired, per-start analysis of the fixed live timing experiment.

The first half of each bootstrap calculation samples seed indices shared by
all policies. Zero-solve resamples remain in the denominator for quantiles.
"""

import math
from statistics import median

import numpy as np

CELLS = [(d, m) for d in ("cifar10", "cifar100") for m in ("plain", "residual")]
ARMS = ("dense", "twin", "tail", "period", "one", "multi", "reuse", "pair")
STARTS, DRAWS, BASE_SEED = 16, 20_000, 92_873
LO, HI = 125, 19_875  # one-based inverse empirical CDF, 98.75% central
PANEL = 2_000
MS = 1_000_000


def _groups(rows):
    groups = {key: {} for key in CELLS}
    for row in rows:
        cell = row["task"], row["model"]
        name = row["arm"]
        if cell not in groups or name not in ARMS:
            raise ValueError("Unexpected cell or policy")
        for field in (
            "seed",
            "stop",
            "wall_ns",
            "setup_ns",
            "validation_ns",
            "images",
            "secondary",
        ):
            if type(row[field]) is not int or row[field] < 0:
                raise ValueError(f"Invalid {field}")
        if row["wall_ns"] <= 0 or row["setup_ns"] + row["validation_ns"] > row["wall_ns"]:
            raise ValueError("Inconsistent timing receipt")
        if row["stop"] not in range(10, 161, 10) or type(row["solved"]) is not bool:
            raise ValueError("Invalid stopping outcome")
        if not row["solved"] and row["stop"] != 160:
            raise ValueError("Unsolved attempt must pay through the horizon")
        if row["secondary"] > PANEL:
            raise ValueError("Secondary count out of range")
        if "checks" in row and (
            not isinstance(row["checks"], list)
            or not all(isinstance(entry, dict) for entry in row["checks"])
        ):
            raise ValueError("Expected check records")
        record = groups[cell].setdefault(row["seed"], {})
        if name in record:
            raise ValueError("Repeated seed and policy")
        record[name] = row
    for records in groups.values():
        if len(records) != STARTS or any(set(x) != set(ARMS) for x in records.values()):
            raise ValueError("Expected 16 complete, paired starts per cell")
    return groups


def _arm(rows):
    hits = [r for r in rows if r["solved"]]
    wall = sum(r["wall_ns"] for r in rows)
    return {
        "solves": len(hits),
        "wall_ms": wall / MS,
        "ms_per_solve": wall / (MS * len(hits)) if hits else None,
        "checks": sum(len(r["checks"]) for r in rows) if all("checks" in r for r in rows) else None,
        "images": sum(r["images"] for r in rows),
        "updates": sum(r["stop"] for r in rows),
        "setup_ms": sum(r["setup_ns"] for r in rows) / MS,
        "validation_ms": sum(r["validation_ns"] for r in rows) / MS,
        "secondary_all": sum(r["secondary"] for r in rows) / (PANEL * len(rows)),
        "secondary_solved": sum(r["secondary"] for r in hits) / (PANEL * len(hits))
        if hits
        else None,
    }


def _bootstrap(candidate, ref):
    """Ratios of resampled totals, keeping all undefined draws at −infinity."""
    wc, sc = candidate
    wr, sr = ref
    both = (sc == 0) & (sr == 0)
    only_c = (sc == 0) & (sr > 0)
    only_r = (sr == 0) & (sc > 0)
    valid = (sc > 0) & (sr > 0)
    values = np.full(DRAWS, -np.inf)
    values[valid] = 100 * (1 - (wc[valid] * sr[valid]) / (wr[valid] * sc[valid]))
    samples = np.partition(values, [LO - 1, HI - 1])
    low, high = map(float, (samples[LO - 1], samples[HI - 1]))
    return {
        "lower_pct": low if math.isfinite(low) else None,
        "upper_pct": high if math.isfinite(high) else None,
        "invalid": int((~valid).sum()),
        "both_zero": int(both.sum()),
        "multi_zero_only": int(only_c.sum()),
        "reference_zero_only": int(only_r.sum()),
    }


def _paired(candidate, reference):
    pairs = list(zip(candidate, reference, strict=True))
    common = [(a, b) for a, b in pairs if a["solved"] and b["solved"]]
    return {
        "lost": sum(b["solved"] and not a["solved"] for a, b in pairs),
        "gained": sum(a["solved"] and not b["solved"] for a, b in pairs),
        "common": len(common),
        "delayed": sum(a["stop"] > b["stop"] for a, b in common),
        "earlier": sum(a["stop"] < b["stop"] for a, b in common),
        "stop_changed": sum(a["stop"] != b["stop"] for a, b in pairs),
        "same_stop_secondary_changed": sum(
            a["stop"] == b["stop"] and a["secondary"] != b["secondary"] for a, b in pairs
        ),
        "secondary_delta_pp": 100
        * sum(a["secondary"] - b["secondary"] for a, b in common)
        / (PANEL * len(common))
        if common
        else None,
    }


def _identical(comparison):
    return all(
        comparison[k] == 0
        for k in ("lost", "gained", "stop_changed", "same_stop_secondary_changed")
    )


def _cell(cell, records):
    seeds = sorted(records)
    arms = {a: [records[j][a] for j in seeds] for a in ARMS}
    stats = {a: _arm(rows) for a, rows in arms.items()}
    # Doubled totals let the dense/twin pair enter with their arithmetic mean
    # at each seed, preserving exact comparisons to the 5% criterion.
    receipts = {
        a: ([2 * r["wall_ns"] for r in rows], [2 * int(r["solved"]) for r in rows])
        for a, rows in arms.items()
    }
    receipts["average"] = tuple(
        [x // 2 + y // 2 for x, y in zip(d, t, strict=True)]
        for d, t in zip(receipts["dense"], receipts["twin"], strict=True)
    )
    rng_seed = BASE_SEED + CELLS.index(cell)
    ix = np.random.Generator(np.random.PCG64(rng_seed)).integers(0, STARTS, size=(DRAWS, STARTS))
    boot = {
        a: tuple(np.asarray(v, dtype=np.float64)[ix].sum(axis=1) for v in pair)
        for a, pair in receipts.items()
    }
    wc, sc = map(sum, receipts["multi"])
    comparisons = {}
    for name, (w, s) in receipts.items():
        if name == "multi":
            continue
        wr, sr = sum(w), sum(s)
        ratio = wc * sr / (wr * sc) if sc and sr else None
        comparisons[name] = {
            "reference_ms_per_solve": wr / (MS * sr) if sr else None,
            "cost_ratio": ratio,
            "savings_pct": 100 * (1 - ratio) if ratio is not None else None,
            "median_delta_ms": median(
                (x - y) / (2 * MS) for x, y in zip(receipts["multi"][0], w, strict=True)
            ),
            "bootstrap": _bootstrap(boot["multi"], boot[name]),
            "paired": None if name == "average" else _paired(arms["multi"], arms[name]),
        }
    dense, twin = (sum(receipts[k][0]) for k in ("dense", "twin"))
    noise = {
        "dense_over_twin_pct": 100 * (dense - twin) / twin,
        "median_dense_minus_twin_ms": median(
            (a["wall_ns"] - b["wall_ns"]) / MS
            for a, b in zip(arms["dense"], arms["twin"], strict=True)
        ),
        "paired": _paired(arms["dense"], arms["twin"]),
    }
    wr, sr = map(sum, receipts["average"])
    interval = comparisons["average"]["bootstrap"]
    gate = {
        "at_least_five_pct": bool(sc and sr and 20 * wc * sr <= 19 * wr * sc),
        "positive_lower": interval["lower_pct"] is not None and interval["lower_pct"] > 0,
        "identical_stops_and_secondary": all(
            _identical(comparisons[k]["paired"]) for k in ("dense", "twin")
        ),
        "timing_control": 10 * abs(dense - twin) <= twin,
    }
    fixed = [
        k
        for k in ("average", "tail", "period")
        if comparisons[k]["reference_ms_per_solve"] is not None
    ]
    fastest = min(fixed, key=lambda k: comparisons[k]["reference_ms_per_solve"]) if fixed else None
    return {
        "task": cell[0],
        "model": cell[1],
        "seeds": seeds,
        "bootstrap_seed": rng_seed,
        "arms": stats,
        "comparisons": comparisons,
        "noise": noise,
        "fastest_fixed": fastest,
        "gate": gate,
        "passed": all(gate.values()),
    }


def _fmt(x, decimal=2):
    return "—" if x is None else f"{x:,.{decimal}f}"


def _interval(boot):
    def endpoint(v):
        return "−∞" if v is None else _fmt(v)

    return f"[{endpoint(boot['lower_pct'])}, {endpoint(boot['upper_pct'])}]"


def _table(header, rows):
    return [
        "| " + " | ".join(header) + " |",
        "|---|" + "---:|" * (len(header) - 1),
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ]


def _name(c):
    return f"CIFAR-{c['task'][5:]} {c['model']}"


def _report(cells):
    n = sum(c["passed"] for c in cells)
    lines = [
        "# Live validation costs and first-hit fidelity",
        "",
        (
            f"**Joint timing and fidelity criterion {'met' if n == 4 else 'not met'}.** {n} of 4 cells passed. An overall positive claim also requires the separate integrity audit. Each cell has 16 paired starts. "
            "The primary comparison is multi versus the per-seed mean of dense and twin. All failures are charged. "
            "Wall time includes setup, updates and monitoring. Post-run auditing is excluded."
        ),
        "",
        (
            "Passing requires at least 5% lower time per verified solve, a strictly positive lower interval endpoint, "
            "matching stop and success for each start, identical secondary counts at matching stops against both dense "
            "controls, and |total dense time / total twin time − 1| ≤ 10%. All four cells must pass."
        ),
        "",
    ]
    headline = []
    for c in cells:
        comp = c["comparisons"]
        av = comp["average"]
        f = c["fastest_fixed"]
        headline.append(
            [
                _name(c),
                _fmt(av["reference_ms_per_solve"]),
                _fmt(c["arms"]["multi"]["ms_per_solve"]),
                _fmt(av["savings_pct"]),
                _interval(av["bootstrap"]),
                _fmt(c["noise"]["dense_over_twin_pct"]),
                f or "—",
                _fmt(comp[f]["savings_pct"] if f else None),
                "Pass" if c["passed"] else "Fail",
            ]
        )
    lines += _table(
        [
            "Cell",
            "Dense mean ms/solve",
            "Multi ms/solve",
            "Saved %",
            "98.75% interval",
            "Control Δ %",
            "Fastest fixed",
            "Saved vs fastest %",
            "Gate",
        ],
        headline,
    )
    lines += [
        "",
        (
            "Fastest fixed is the least observed cost per solve among average, tail and period with at least one solve. "
            "This hindsight comparison has no selection adjustment. A sparse schedule can delay or lose a first hit. "
            "A dash denotes an undefined value, including cost with zero solves. Positive savings favor multi."
        ),
        "",
        "## Uncertainty and paired outcomes",
        "",
        (
            "For each cell, 20,000 resamples draw 16 seed indices with replacement from ascending seed order. "
            "All arms use the same index matrix. Central 98.75% empirical percentile intervals use ordered draws 125 and 19,875 "
            "with a four-cell Bonferroni allocation. These bootstrap intervals are descriptive, especially with few solves. "
            "All draws with zero solves in either arm count as −∞ savings for quantiles. Invalid reports the total followed by "
            "multi only, reference only and both. This convention also applies when the reference alone is undefined."
        ),
        "",
        (
            "The cost ratio divides multi by the named reference. Median Δ is the paired difference in attempt wall time in ms, "
            "multi minus reference, including failures. Lost and gained count solves unique to reference and multi respectively. "
            "Delays, earlier stops and secondary accuracy differences in percentage points use common solves. "
            "Mismatch counts different secondary counts on equal stops, including failures. "
            "The secondary panel has 2,000 images. All and Solved are the mean secondary accuracies in percent on all starts and on solves."
        ),
        "",
    ]
    for c in cells:
        gate = c["gate"]
        failed = [k.replace("_", " ") for k, v in gate.items() if not v]
        noise = c["noise"]
        lines += [
            f"## {_name(c)}",
            "",
            f"PCG64 seed {c['bootstrap_seed']}. "
            f"Median paired dense minus twin duration was {_fmt(noise['median_dense_minus_twin_ms'])} ms. "
            f"Dense and twin {'agreed on stops and outcomes' if _identical(noise['paired']) else 'differed on outcomes'}. "
            + (
                "The failed conditions were " + ", ".join(failed) + "."
                if failed
                else "All primary conditions passed."
            ),
            "",
        ]
        arm_rows = []
        for name, r in c["arms"].items():
            arm_rows.append(
                [
                    name,
                    r["solves"],
                    _fmt(r["ms_per_solve"]),
                    _fmt(r["wall_ms"]),
                    _fmt(r["setup_ms"]),
                    _fmt(r["validation_ms"]),
                    r["updates"],
                    r["checks"] if r["checks"] is not None else "—",
                    r["images"],
                    _fmt(r["secondary_all"] * 100),
                    _fmt(
                        100 * r["secondary_solved"] if r["secondary_solved"] is not None else None
                    ),
                ]
            )
        lines += _table(
            [
                "Arm",
                "Solves",
                "ms/solve",
                "Total ms",
                "Setup ms",
                "Validation ms",
                "Updates",
                "Checks",
                "Images",
                "All %",
                "Solved %",
            ],
            arm_rows,
        )
        effects = []
        outcomes = []
        for name in ("average", *(x for x in ARMS if x != "multi")):
            r = c["comparisons"][name]
            b = r["bootstrap"]
            effects.append(
                [
                    name,
                    _fmt(r["cost_ratio"], 4),
                    _fmt(r["savings_pct"]),
                    _interval(b),
                    _fmt(r["median_delta_ms"]),
                    f"{b['invalid']} ({b['multi_zero_only']}, {b['reference_zero_only']}, {b['both_zero']})",
                ]
            )
            p = r["paired"]
            if p is not None:
                outcomes.append(
                    [
                        name,
                        p["lost"],
                        p["gained"],
                        p["common"],
                        p["delayed"],
                        p["earlier"],
                        p["same_stop_secondary_changed"],
                        _fmt(p["secondary_delta_pp"], 3),
                    ]
                )
        lines += [
            "",
            *_table(
                ["Reference", "Ratio", "Saved %", "98.75% interval", "Median Δ ms", "Invalid"],
                effects,
            ),
            "",
            *_table(
                [
                    "Reference",
                    "Lost",
                    "Gained",
                    "Common",
                    "Delayed",
                    "Earlier",
                    "Mismatch",
                    "Secondary Δ pp",
                ],
                outcomes,
            ),
            "",
        ]
    return "\n".join(lines).rstrip() + "\n"


def analyze(rows):
    """Return a strict JSON-compatible summary and a Markdown report."""
    cells = [_cell(cell, records) for cell, records in _groups(rows).items()]
    return {
        "passed": all(c["passed"] for c in cells),
        "cells": cells,
        "draws": DRAWS,
        "coverage": 0.9875,
    }, _report(cells)
