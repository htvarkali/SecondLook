"""Exploratory leave-one-seed-out transfer. No collection or primary analysis."""

from fractions import Fraction

from schedule_report import TARGETS, _group
from schedules import DENSE, PERIODS, H, analyze

METHODS = {
    "actual": "Full log",
    "persistent": "Persist",
    "periodic": "Best period",
    "support": "Support",
    "dense": "Dense",
    "two": "Every 2",
    "four": "Every 4",
    "end": "Endpoints",
}


def _median(train, field):
    values = sorted(value for row in train for value in row[field])
    # 240 training intervals, 255 A checks. Round exact half ties to even.
    lo, hi = (len(values) - 1) // 2, len(values) // 2
    return round(Fraction(values[lo] + values[hi], 2))


def _fit(train, target):
    """Panel A and component times on the 15 training seeds only."""
    a = _median(train, "update_ns")
    v = _median(train, "a_ns")
    data = [[k >= target for k in row["a_hits"]] for row in train]
    fit = analyze(data, a, v)
    # No finite minimizer when A has no hit. In this case choose the
    # smallest allowed mask for all three optimizers. Keep the fold.
    masks = {
        "actual": fit["winner"]["mask"] if fit["winner"] else 0,
        "persistent": fit["imputed"]["mask"] if fit["imputed"] else 0,
        "periodic": fit["periodic"]["mask"] if fit["periodic"] else 0,
        "support": fit["reference"]["mask"],
        "dense": DENSE,
        "two": PERIODS[2],
        "four": PERIODS[4],
        "end": 0,
    }
    return a, v, fit["dense"]["solves"], masks


def _replay(mask, bits, a, v):
    steps = [0, *(t for t in range(1, H) if mask & (1 << (t - 1))), H]
    for checks, t in enumerate(steps, start=1):
        if bits[t] or t == H:
            return {
                "mask": mask,
                "steps": steps,
                "intervals": t,
                "checks": checks,
                "detected": bits[t],
                "work_ns": t * a + checks * v,
            }
    raise ArithmeticError("Missing horizon")


def _fold(train, held):
    target = TARGETS[held["task"]][1]
    a, v, count, masks = _fit(train, target)
    bits = [k >= target for k in held["b_hits"]]
    return {
        "task": held["task"],
        "model": held["model"],
        "seed": held["seed"],
        "target": target,
        "train_seeds": [row["seed"] for row in train],
        "interval_ns": a,
        "check_ns": v,
        "fit_detections": count,
        "fallback": count == 0,
        "held_first_hit": bits.index(True) if any(bits) else None,
        "decisions": {key: _replay(mask, bits, a, v) for key, mask in masks.items()},
    }


def aggregate(folds):
    """Totals for one cell. Every failed attempt contributes its full work."""
    decisions = [fold["decisions"] for fold in folds]
    totals = {}
    for key in METHODS:
        work = sum(d[key]["work_ns"] for d in decisions)
        detected = sum(d[key]["detected"] for d in decisions)
        totals[key] = {
            "work_ns": work,
            "detections": detected,
            "cost_ns": work / detected if detected else None,
            "full_only": sum(d["actual"]["detected"] and not d[key]["detected"] for d in decisions),
            "other_only": sum(
                d[key]["detected"] and not d["actual"]["detected"] for d in decisions
            ),
        }
    return totals


def _entry(result):
    cost = result["cost_ns"]
    return f"{cost / 1e6:,.2f} ({result['detections']})" if cost is not None else "∞ (0)"


def _markdown(cells):
    lines = [
        "## Exploratory cross-panel transfer",
        "",
        "For each held seed we fit schedules to the other 15 seeds on panel A and "
        "score the fixed choices on the held seed’s panel B. Targets are 30% on "
        "CIFAR-10 and 8% on CIFAR-100. Entries give modeled milliseconds per detection "
        "with the number of detections out of 16 in parentheses. Each ratio divides "
        "total work, including failed starts, by total detections. ∞ denotes zero detections.",
        "",
        "| Cell | " + " | ".join(METHODS.values()) + " |",
        "|---|" + "---:|" * len(METHODS),
    ]
    pairs = []
    for (task, model), folds in cells.items():
        totals = aggregate(folds)
        name = f"{task.upper()} {model}"
        entries = [_entry(totals[key]) for key in METHODS]
        lines.append(f"| {name} | " + " | ".join(entries) + " |")
        p = totals["persistent"]
        different = sum(
            f["decisions"]["actual"]["mask"] != f["decisions"]["persistent"]["mask"] for f in folds
        )
        fallback = sum(f["fallback"] for f in folds)
        pairs.append(
            f"| {name} | {different} | {p['full_only']} | {p['other_only']} | {fallback} |"
        )
    lines.extend(
        [
            "",
            "Full log optimizes the observed A histories. Persist assumes every success "
            "continues. Each searches all 32,768 schedules. Best period searches strides "
            "1–16 on observed histories. Support checks every distinct first hit. Every "
            "schedule checks at zero and, if still running, at 160 updates. One interval "
            "is ten updates. Ties favor the smallest mask. With no A hits, all three "
            "optimizers fall back to endpoints and the held seed still counts.",
            "",
            "| Cell | Full and Persist masks differ | Only Full detects | Only Persist detects | "
            "No training hit |",
            "|---|---:|---:|---:|---:|",
            *pairs,
            "",
            "Each fold uses the training seeds’ median interval time and median A-check "
            "time for every method, including on B. Charging stops on the first observed "
            "hit or at the horizon. The seeds share training images and validation panels, "
            "and the folds overlap. This exploratory replay reuses the same development "
            "records. It provides no independent replication, inference or measured speedup.",
        ]
    )
    return "\n".join(lines)


def transfer_report(rows):
    """Return 64 paired fold records and separate exploratory Markdown."""
    cells = {}
    for key, group in _group(rows).items():
        ordered = sorted(group, key=lambda row: row["seed"])
        cells[key] = [_fold(ordered[:i] + ordered[i + 1 :], held) for i, held in enumerate(ordered)]
    return [fold for folds in cells.values() for fold in folds], _markdown(cells)
