"""Audit the scripted timing pilot, then isolate overlap with a late start."""

import csv
import json
import math
from itertools import product
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent
BLOCKS = range(6)
GAPS = (5, 40)
# Each pair gives the number skipped and number rejected. None means full checks.
POLICIES = {
    "full": (0, None), "screen0": (0, 0), "screen3": (0, 3),
    "screen6": (0, 6), "screen9": (0, 9), "late3": (3, None),
    "late3screen3": (3, 3),
}


def load_table(path, measured):
    fields = (["block", "interval", "policy", "ms"] if measured else
              ["interval", "policy", "predicted_ms", "predicted_saving_pct"])
    expected = set(product(GAPS, POLICIES, BLOCKS) if measured else product(GAPS, POLICIES))
    table = {}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != fields:
            raise ValueError(f"Unexpected columns in {path.name}")
        for row in rows:
            if measured:
                block, gap, policy, ms = row
                key = (int(gap), policy, int(block))
                value = float(ms)
            else:
                gap, policy, ms, pct = row
                key = (int(gap), policy)
                value = (float(ms), float(pct))
                if not math.isfinite(value[1]):
                    raise ValueError("Nonfinite forecast")
            if key not in expected or key in table:
                raise ValueError(f"Unexpected or repeated row {key}")
            if not (0 < float(ms) < math.inf):
                raise ValueError(f"Invalid duration at {key}")
            table[key] = value
    if table.keys() != expected:
        raise ValueError(f"Incomplete table in {path.name}")
    return table


def prices(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    segments = data["segments_ms"]
    values = (data["step_ms"], data["reorder_ms"], segments["0-6000"],
              segments["0-2560"], segments["2560-6000"])
    if data["cell"] != "residual-100" or any(
        type(v) not in (int, float) or not 0 < v < math.inf for v in values
    ):
        raise ValueError("Invalid component prices")
    return values


def mask(skip, rejected):
    """Allocate rejections at the midpoints of evenly spaced failure bins."""
    return {skip + (2*i + 1)*(9-skip)//(2*rejected) for i in range(rejected)}


def retained_bounds(failures, skipped, rejected):
    if not (0 <= skipped <= failures and 0 <= rejected <= failures):
        raise ValueError("Impossible checkpoint count")
    return max(0, rejected-skipped), min(rejected, failures-skipped)


def saving(method, baseline):
    return 100 * (1 - method / baseline)


def diagnostic(path):
    """Separate synchronized rerun. A row contains per-trial mean costs."""
    fields = ["block", "interval", "policy", "load", "step_ms", "full_ms",
              "reject_ms", "complete_ms", "total_ms"]
    missing = set(product(GAPS, POLICIES, BLOCKS))
    loads = []
    steps = {k: [] for k in GAPS}
    checks = {k: [] for k in GAPS}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != fields:
            raise ValueError("Unexpected diagnostic columns")
        for row in rows:
            block, gap, name, load, step, full, reject, complete, total = row
            gap = int(gap)
            key = (gap, name, int(block))
            if key not in missing:
                raise ValueError("Repeated or unknown diagnostic trial")
            missing.remove(key)
            screen = POLICIES[name][1]
            required = (screen is None, bool(screen), screen is not None)
            if tuple(map(bool, (full, reject, complete))) != required:
                raise ValueError("Unexpected diagnostic measurements")
            if not 0 <= float(load) < math.inf or not all(
                0 < float(v) < math.inf for v in (step, full, reject, complete, total) if v
            ) or not step or not total:
                raise ValueError("Invalid diagnostic measurement")
            loads.append(float(load))
            steps[gap].append(float(step))
            if full:
                checks[gap].append(float(full))
    if missing:
        raise ValueError("Incomplete diagnostic")
    return {"load_range": [min(loads), max(loads)],
            "median_step_ms": {k: median(steps[k]) for k in GAPS},
            "median_full_ms": {k: median(checks[k]) for k in GAPS}}


def audit(data=DATA):
    measured = load_table(data / "timed.csv", True)
    predicted = load_table(data / "predicted.csv", False)
    step, setup, full, prefix, suffix = prices(data / "prices.json")
    misses, wrong_sign, wrong_order = [], [], []
    comparisons, spread, excess = {}, {}, []
    for gap in GAPS:
        training = 10 * gap * step
        totals = {name: sum(measured[gap, name, b] for b in BLOCKS) for name in POLICIES}
        spread[gap] = {}
        for name, (skip, reject) in POLICIES.items():
            elapsed = training + (10-skip)*full
            if reject is not None:
                elapsed = training + setup + (10-skip)*(prefix+suffix) - reject*suffix
            pct = saving(elapsed, training + 10*full)
            if predicted[gap, name] != (round(elapsed, 2), round(pct, 2)):
                raise ValueError(f"Price replay disagrees with forecast for {gap}, {name}")
            excess.append(100 * (totals[name] / len(BLOCKS) / predicted[gap, name][0] - 1))
            if name == "full":
                continue
            each = [saving(measured[gap, name, b], measured[gap, "full", b]) for b in BLOCKS]
            spread[gap][name] = [min(each), max(each)]
            forecast = predicted[gap, name][1]
            observed = saving(totals[name], totals["full"])
            if abs(forecast - observed) > 2:
                misses.append((gap, name))
            if abs(forecast) > 1 and forecast * observed < 0:
                wrong_sign.append((gap, name))
        if ((totals["screen3"] < totals["late3"]) !=
                (predicted[gap, "screen3"][0] < predicted[gap, "late3"][0])):
            wrong_order.append(gap)

        # Post hoc comparison. The baseline here is late full, not dense full.
        base = training + 7*full
        overhead = setup + 7*(prefix + suffix - full)
        gains = [100 * (m*suffix - overhead) / base for m in range(4)]
        pairs = [(measured[gap, "late3", b], measured[gap, "late3screen3", b]) for b in BLOCKS]
        late, hybrid = totals["late3"], totals["late3screen3"]
        omitted = [saving(hybrid-y, late-x) for x, y in pairs]
        lo, hi = retained_bounds(9, 3, 3)
        comparisons[gap] = {
            "range_pct": [gains[lo], gains[hi]],
            "scripted_pct": gains[len(mask(3, 3))],
            "preserved_pct": gains[len(mask(0, 3) - set(range(3)))],
            "observed_scripted_pct": saving(hybrid, late),
            "wins": sum(y < x for x, y in pairs),
            "omit_one_pct": [min(omitted), max(omitted)],
        }
    return {"misses_over_two_points": misses, "wrong_sign": wrong_sign,
            "wrong_order": wrong_order, "late_comparisons": comparisons,
            "mean_time_excess_pct": [min(excess), max(excess)],
            "block_range_vs_full_pct": spread, "diagnostic": diagnostic(data / "phases.csv")}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
