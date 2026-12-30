"""Paired timing, resource counts and stopping fidelity for four read policies."""

import numpy as np
import stats_sync as sync

TASKS = ("noisy100", "tiny200")
STARTS = {"plain": 24, "residual": 8}
ARMS = ("full", "fixed", "adaptive", "joint")
CONTRASTS = (
    ("fixed", "full"),
    ("adaptive", "full"),
    ("joint", "full"),
    ("joint", "fixed"),
    ("joint", "adaptive"),
    ("adaptive", "fixed"),
)
PRIMARY = "joint vs full"
MS = sync.MS


def _validate(rows):
    groups = {(model, task): {} for model in STARTS for task in TASKS}
    for row in rows:
        key = row["model"], row["task"]
        seed, arm = row["seed"], row["arm"]
        if key not in groups or type(seed) is not int or arm not in ARMS:
            raise ValueError("Unexpected model, task, seed or arm")
        group = groups[key].setdefault(seed, {})
        if arm in group:
            raise ValueError("Duplicate attempt")
        for field in ("wall_ns", "audit_ns", "stop", "images", "secondary"):
            if type(row[field]) is not int or row[field] < 0:
                raise ValueError(f"Invalid {field}")
        if not row["wall_ns"] or row["secondary"] > sync.PANEL:
            raise ValueError("Invalid wall clock or secondary count")
        if type(row["solved"]) is not bool or row["stop"] not in range(10, sync.HORIZON + 1, 10):
            raise ValueError("Bad stop or success flag")
        if not row["solved"] and row["stop"] != sync.HORIZON:
            raise ValueError("Failed run ended before the horizon")
        checks = row["checks"]
        if not isinstance(checks, list) or not checks or checks[-1]["step"] != row["stop"]:
            raise ValueError("Inconsistent terminal check")
        prev = 0
        for check in checks:
            if (
                type(check["step"]) is not int
                or check["step"] <= prev
                or check["step"] % 10
                or type(check["images"]) is not int
                or not 0 < check["images"] <= 6000
                or not isinstance(check.get("stages"), list)
                or not check["stages"]
            ):
                raise ValueError("Invalid observation")
            prev = check["step"]
        if sum(c["images"] for c in checks) != row["images"]:
            raise ValueError("Images differ from the recorded checks")
        group[arm] = row
    for (model, _), records in groups.items():
        if len(records) != STARTS[model] or any(set(g) != set(ARMS) for g in records.values()):
            raise ValueError("Incomplete roster")
    return groups


def _resample(receipts, n, seed):
    # The same indices enter all contrasts in the cell. Preserve integer
    # products in the imported bootstrap even for unusually large clocks.
    indexes = np.random.Generator(np.random.PCG64(seed)).integers(n, size=(sync.DRAWS, n))
    largest = max(max(times) for times, _ in receipts.values())
    dtype = np.int64 if 2 * n * n * largest <= int(np.iinfo(np.int64).max) else object
    return {
        name: tuple(np.asarray(v, dtype=dtype)[indexes].sum(axis=1) for v in pair)
        for name, pair in receipts.items()
    }


def _sensitivity(seeds, arms):
    """Descriptive leave-one-block-out savings. These estimates overlap."""
    rows = []
    for start in range(0, len(seeds), 4):

        def cost(arm, start=start):
            retained = arms[arm][:start] + arms[arm][start + 4 :]
            return sum(r["wall_ns"] for r in retained), sum(r["solved"] for r in retained)

        wc, sc = cost("joint")
        wr, sr = cost("full")
        saving = 100 * (wr * sc - wc * sr) / (wr * sc) if sc and sr else None
        rows.append(
            {
                "omitted": seeds[start : start + 4],
                "joint_hits": sc,
                "full_hits": sr,
                "savings_pct": saving,
            }
        )
    return rows


def _cell(model, task, records, integrity_passed):
    seeds = sorted(records)
    n = len(seeds)
    arms = {a: [records[s][a] for s in seeds] for a in ARMS}
    totals = {}
    receipts = {}
    for name, rows in arms.items():
        summary = sync._totals(rows, 0)
        del summary["with_calibration_ms_per_solve"]
        summary["reads"] = sum(len(c["stages"]) for r in rows for c in r["checks"])
        totals[name] = summary
        # sync._compare expects doubled time and hit units, including for the median.
        receipts[name] = ([2 * r["wall_ns"] for r in rows], [2 * int(r["solved"]) for r in rows])
    seed = 51100 + 10 * list(STARTS).index(model) + TASKS.index(task)
    samples = _resample(receipts, n, seed)
    comparisons = {}
    outcomes = {}
    for a, b in CONTRASTS:
        name = f"{a} vs {b}"
        comp = sync._compare(a, b, receipts, samples, 0)
        del comp["with_calibration_savings_pct"]
        del comp["exploratory_positive"]
        comparisons[name] = comp
        outcomes[name] = sync._outcomes(arms[a], arms[b])
    gates = {}
    if model == "plain":
        gates = {
            "integrity": integrity_passed,
            "at_least_12_full_hits": totals["full"]["solves"] >= 12,
            "matched_outcomes": all(
                outcomes[PRIMARY][k] == 0
                for k in ("lost", "gained", "stop_changed", "secondary_changed")
            ),
            "at_least_five_pct": comparisons[PRIMARY]["at_least_five_pct"],
            "positive_lower": comparisons[PRIMARY]["positive_lower"],
        }
    return {
        "model": model,
        "task": task,
        "seeds": seeds,
        "bootstrap_seed": seed,
        "arms": totals,
        "comparisons": comparisons,
        "outcomes": outcomes,
        "gates": gates,
        "passed": all(gates.values()) if gates else None,
        "leave_block_out": _sensitivity(seeds, arms),
    }


def _report(cell):
    n = len(cell["seeds"])
    decision = "Exploratory transfer only."
    if cell["gates"]:
        failures = [k.replace("_", " ") for k, v in cell["gates"].items() if not v]
        decision = (
            "Primary comparison passed."
            if not failures
            else "Primary comparison failed on " + ", ".join(failures) + "."
        )
    lines = [
        f"## {cell['model']} · {cell['task']}",
        "",
        f"{n} paired starts. {decision} Bootstrap seed {cell['bootstrap_seed']}.",
        "",
        *sync._table(
            [
                "Arm",
                "Hits",
                "Wall ms",
                "ms/hit",
                "Audit ms",
                "Updates",
                "Checks",
                "Images",
                "Reads",
                "Secondary %",
            ],
            [
                [
                    a,
                    v["solves"],
                    sync._fmt(v["wall_ns"] / MS),
                    sync._fmt(v["ms_per_solve"]),
                    sync._fmt(v["audit_ns"] / MS),
                    v["updates"],
                    v["checks"],
                    v["images"],
                    v["reads"],
                    sync._fmt(100 * v["secondary_all"]),
                ]
                for a, v in cell["arms"].items()
            ],
        ),
        "",
        *sync._table(
            [
                "Contrast",
                "Saved %",
                "97.5% interval",
                "Undefined draws",
                "Median Δ ms",
                "Faster starts",
                "Ties",
            ],
            [
                [
                    name,
                    sync._fmt(v["savings_pct"]),
                    sync._interval(v["bootstrap"]),
                    v["bootstrap"]["invalid"],
                    sync._fmt(v["median_delta_ms"]),
                    v["wins"],
                    v["ties"],
                ]
                for name, v in cell["comparisons"].items()
            ],
        ),
        "",
        *sync._table(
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
                    sync._fmt(v["secondary_delta_pp"]),
                ]
                for name, v in cell["outcomes"].items()
            ],
        ),
        "",
        "Joint savings against full after omitting each successive block of four starts, in ascending seed order, are "
        + ", ".join(
            sync._fmt(r["savings_pct"]) + "%" if r["savings_pct"] is not None else "undefined"
            for r in cell["leave_block_out"]
        )
        + ".",
        "",
    ]
    return lines


def analyze(rows, integrity):
    """Return a JSON-compatible summary and report after the independent roster and bit audit."""
    if not isinstance(integrity, dict) or type(integrity.get("passed")) is not bool:
        raise ValueError("Missing integrity decision")
    groups = _validate(rows)
    cells = [
        _cell(model, task, records, integrity["passed"])
        for (model, task), records in groups.items()
    ]
    passed = all(c["passed"] for c in cells if c["model"] == "plain")
    summary = {
        "passed": passed,
        "integrity": integrity,
        "cells": cells,
        "draws": sync.DRAWS,
        "coverage": 0.975,
        "ranks": list(sync.ORDER_STATS),
    }
    lines = [
        "# Timing adaptive validation reads",
        "",
        (
            f"**Joint versus optimized full late on both plain tasks — {'pass' if passed else 'fail'}.** "
            f"The independent integrity audit {'passed' if integrity['passed'] else 'failed'}."
        ),
        "",
        (
            "Only joint versus full on the plain network determines the decision. Both datasets require "
            "a passing integrity audit, at least 12 full hits, identical success flags, stops and secondary counts "
            "on all 24 starts, at least 5% savings and a positive lower endpoint. All other comparisons are exploratory."
        ),
        "",
        (
            "Deployment time per hit divides total wall time by verified hits, including failures through update 240 "
            "in the numerator. Fitting and the separate audit are excluded. Reads count explicit scoring transfers. "
            "Secondary accuracy covers all starts. Savings equal 100 × (1 − first cost per hit / second cost per hit). "
            "The median difference and faster-start counts compare paired wall times. Lost and gained hits belong "
            "to the second and first arm respectively. Delay, earlier detection and secondary differences in percentage "
            "points use common hits. Changed steps and secondary counts use all starts."
        ),
        "",
        (
            "Each cell shares 20,000 paired PCG64 resamples of sorted seeds across contrasts. Nominal 97.5% intervals "
            "use one-based ranks 250 and 19,750. Undefined draws enter as −∞. A dash denotes an undefined point estimate. "
            "These intervals omit shared drift and panel uncertainty and give no simultaneous coverage across all contrasts. "
            "Block omissions overlap and are descriptive only. This single-device study cannot establish wider hardware transfer."
        ),
        "",
    ]
    if {
        "conflicts",
        "matched_positions_checked",
        "first_hit_misses",
        "terminal_misses",
    } <= integrity.keys():
        lines.extend(
            [
                (
                    f"Across {integrity['matched_positions_checked']:,} overlapping prediction positions, "
                    f"the audit recorded {len(integrity['conflicts'])} conflicts, "
                    f"{len(integrity['first_hit_misses'])} missed first hits and "
                    f"{len(integrity['terminal_misses'])} terminal misses. Repeated positions count separately."
                ),
                "",
            ]
        )
    for cell in cells:
        lines.extend(_report(cell))
    return summary, "\n".join(lines)
