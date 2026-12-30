"""Prespecified crossing events on 17 passive checks. No model or policy fitting."""

from decimal import Decimal
from itertools import accumulate, pairwise
from math import isfinite, sqrt
from numbers import Integral, Real

TARGETS = {"cifar10": (200, 300, 400), "cifar100": (40, 80, 120)}
CELLS = [(task, model) for task in TARGETS for model in ("plain", "residual")]
STARTS = 16
H = 16
PANEL = 1000


def _values(row, key):
    values = list(row[key])
    if len(values) != H + 1:
        raise ValueError(f"Expected 17 values in {key}")
    if key == "train_ce":
        if any(
            not isinstance(v, Real) or isinstance(v, bool) or not isfinite(v) or v < 0
            for v in values
        ):
            raise ValueError("Expected finite nonnegative mean training losses")
        # Interpret the recorded decimal values exactly at the strict 1e-6 cutoff.
        return [Decimal(str(v)) for v in values]
    if any(
        not isinstance(v, Integral) or isinstance(v, bool) or not 0 <= v <= PANEL for v in values
    ):
        raise ValueError(f"Invalid count in {key}")
    return list(map(int, values))


def _trace(counts, k):
    hit = [v >= k for v in counts]
    first = hit.index(True) if any(hit) else None
    losses = [j for j in range(1, H + 1) if hit[j - 1] and not hit[j]]
    return {
        "first": first,
        "changes": sum(x != y for x, y in pairwise(hit)),
        "losses": len(losses),
        "recovered": bool(losses) and any(hit[losses[0] + 1 :]),
        "terminal": first is not None and not hit[-1],
    }


def _scan(counts):
    """For adjacent counts u,w exactly the integer thresholds min(u,w)<k<=max(u,w) flip."""
    delta = [0] * (PANEL + 2)
    for u, w in pairwise(counts):
        delta[min(u, w) + 1] += 1
        delta[max(u, w) + 1] -= 1
    changes = list(accumulate(delta[1 : PANEL + 1]))
    best = max(changes)
    return changes.index(best) + 1, best


def _select(a, ce):
    """The only selection step. The second panel is deliberately absent."""
    best = None
    for j in range(1, H):
        drop = a[j] - a[j + 1]
        k = (a[j] + a[j + 1] + 1) // 2
        if (
            drop >= 10
            and max(a[:j]) < k
            and ce[j] - ce[j + 1] > Decimal("0.000001")
            and (best is None or drop > best[0])
        ):
            best = drop, j, k
    return best


def _event(row):
    a, b, ce = (_values(row, key) for key in ("a_hits", "b_hits", "train_ce"))
    chosen = _select(a, ce)
    scan_k, a_changes = _scan(a)
    b_changes = _trace(b, scan_k)["changes"]
    result = {
        "task": row["task"],
        "model": row["model"],
        "seed": int(row["seed"]),
        "candidate": chosen is not None,
        "confirmed": False,
        "ce_nonincreasing": all(u >= v for u, v in pairwise(ce)),
        "ce_strict": all(u > v for u, v in pairwise(ce)),
        "scan_k": scan_k,
        "scan_a_changes": a_changes,
        "scan_b_changes": b_changes,
        "scan_replicated": min(a_changes, b_changes) >= 7,
        "fixed": {
            panel: {str(k): _trace(counts, k) for k in TARGETS[row["task"]]}
            for panel, counts in (("a", a), ("b", b))
        },
        "j": None,
        "k": None,
        "a_drop": None,
        "b_drop": None,
        "ce_drop": None,
        "b_first": None,
        "first_agree": None,
        "a_recovered": None,
        "b_recovered": None,
        "both_unrecovered": None,
        "both_below_end": None,
    }
    if chosen is not None:
        drop, j, k = chosen
        b_first = _trace(b, k)["first"]
        b_drop = b[j] - b[j + 1]
        crossed = b[j] >= k > b[j + 1]
        a_returns = any(v >= k for v in a[j + 2 :])
        b_returns = any(v >= k for v in b[j + 2 :])
        result.update(
            j=j,
            k=k,
            confirmed=crossed and b_drop >= 10,
            a_drop=drop,
            b_drop=b_drop,
            ce_drop=float(ce[j] - ce[j + 1]),
            b_first=b_first,
            first_agree=b_first == j,
            a_recovered=a_returns,
            b_recovered=b_returns if crossed else None,
            both_unrecovered=crossed and not (a_returns or b_returns),
            both_below_end=crossed and max(a[-1], b[-1]) < k,
        )
    return result


def _wilson(success, n):
    if not n:
        return "—"
    z = 1.959963984540054
    p = success / n
    mid = success + z * z / 2
    radius = z * sqrt(n * p * (1 - p) + z * z / 4)
    den = n + z * z
    return f"{max(0, (mid - radius) / den):.1%}–{min(1, (mid + radius) / den):.1%}"


def _name(cell):
    return f"CIFAR-{cell[0][5:]} {cell[1]}"


def _fraction(count, total):
    return f"{count}/{total}" if total else "—"


def _fixed_table(groups):
    lines = [
        "### Fixed thresholds on each panel",
        "",
        (
            "Counts are starts. A loss is a transition from meeting the target to missing it. "
            "Recovered means the first loss was followed by a hit. Below at end requires an earlier "
            "hit. Both can hold after repeated losses. Changes count transitions in either direction."
        ),
        "",
        "| Cell | Panel | Target | Hit | Never | Lost | Recovered | Below at end | ≥2 losses | ≥7 changes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cell, group in groups.items():
        for k in TARGETS[cell[0]]:
            for panel in ("a", "b"):
                traces = [r["fixed"][panel][str(k)] for r in group]
                hits = sum(t["first"] is not None for t in traces)
                lines.append(
                    f"| {_name(cell)} | {panel.upper()} | {k / 10:g}% | {hits} | {len(group) - hits} | "
                    f"{sum(t['losses'] > 0 for t in traces)} | {sum(t['recovered'] for t in traces)} | "
                    f"{sum(t['terminal'] for t in traces)} | {sum(t['losses'] >= 2 for t in traces)} | "
                    f"{sum(t['changes'] >= 7 for t in traces)} |"
                )
    return lines


def event_report(rows):
    """Return one JSON-safe dict per supplied start, then a Markdown section.

    j and b_first use checkpoint indices 0..16. Missing rows always block a pass.
    """
    groups = {cell: [] for cell in CELLS}
    seen = set()
    for row in rows:
        cell = row["task"], row["model"]
        seed = row["seed"]
        if cell not in groups or isinstance(seed, bool) or not isinstance(seed, Integral):
            raise ValueError("Unexpected task, architecture or seed")
        base = 84000 + 1000 * CELLS.index(cell)
        if seed not in range(base, base + STARTS) or seed in seen:
            raise ValueError(f"Duplicate or unexpected seed {seed}")
        seen.add(seed)
        groups[cell].append(_event(row))

    primary, details, scan = [], [], []
    passing = 0
    for cell, group in groups.items():
        group.sort(key=lambda r: r["seed"])
        n = len(group)
        candidates = [r for r in group if r["candidate"]]
        confirmed = [r for r in candidates if r["confirmed"]]
        c, d = len(candidates), len(confirmed)
        passing += n == STARTS and d >= 4
        primary.append(
            f"| {_name(cell)} | {n}/16 | {c} | {_wilson(c, n)} | {d} | {_wilson(d, n)} | "
            f"{sum(r['ce_nonincreasing'] for r in group)} | {sum(r['ce_strict'] for r in group)} |"
        )
        values = [
            _name(cell),
            _fraction(sum(r["a_recovered"] for r in candidates), c),
            _fraction(sum(r["first_agree"] for r in candidates), c),
            _fraction(sum(r["first_agree"] for r in confirmed), d),
            _fraction(sum(r["both_unrecovered"] for r in confirmed), d),
            _fraction(sum(r["both_below_end"] for r in confirmed), d),
            _fraction(sum(r["j"] == H - 1 for r in confirmed), d),
        ]
        details.append("| " + " | ".join(values) + " |")
        scan.append(
            f"| {_name(cell)} | {sum(r['scan_a_changes'] >= 7 for r in group)} | "
            f"{sum(r['scan_replicated'] for r in group)} |"
        )

    complete = len(seen) == len(CELLS) * STARTS
    if complete:
        verdict = "Criterion met" if passing >= 3 else "Criterion not met"
    else:
        verdict = "Incomplete study, positive verdict blocked"
    lines = [
        "## Validation reversals during a local training loss decrease",
        "",
        (
            f"**{verdict}.** {passing}/4 complete cells had at least 4 confirmed starts out of 16. "
            "The descriptive criterion requires at least three cells, covering both tasks and models."
        ),
        "",
        (
            "Panel A selects one first-hit reversal per start, preferring the largest drop and then "
            "the earliest pair. Panel B must cross the same threshold at that pair. Each drop must be "
            "at least 10 of 1,000 correct while full training loss falls by more than 0.000001. "
            "Starts without a candidate count as unconfirmed."
        ),
        "",
        "| Cell | Observed | A candidates | 95% Wilson | B confirmed | 95% Wilson | CE never rises | CE always falls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *primary,
        "",
        (
            "Intervals use all observed starts in each cell, conditional on the fixed data panels. "
            "The last two columns count starts across all 17 checks. Local improvement does not "
            "require uninterrupted improvement. No claim concerns steps between checks."
        ),
        "",
        "### Follow-up at the selected threshold",
        "",
        (
            "First-hit agreement requires B’s first hit at the same check as A. Confirmation alone "
            "allows an earlier B hit. Neither returns means both remain below target after the drop. "
            "The last column counts drops ending at the horizon, with no later observation."
        ),
        "",
        "| Cell | A returns / candidates | Agree / candidates | Agree / confirmed | Neither returns / confirmed | Both end below / confirmed | No follow-up / confirmed |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *details,
        "",
        *_fixed_table(groups),
        "",
        "### Secondary scan of 1,000 thresholds",
        "",
        (
            "Each start uses the smallest positive correct count maximizing the number of changes on A. "
            "B uses exactly that threshold. Counts include all observed starts in each cell."
        ),
        "",
        "| Cell | ≥7 changes on A | ≥7 on both |",
        "|---|---:|---:|",
        *scan,
    ]
    return [r for group in groups.values() for r in group], "\n".join(lines) + "\n"
