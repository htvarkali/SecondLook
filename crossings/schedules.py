"""Exact offline comparisons on complete passive trajectories, not a policy fit.

Mask bit t-1 selects interior interval t. Zero and horizon 16 are always checked
if still running. Ties select the numerically smallest mask. All selected masks
are scored on the *actual* log except "imputed", which scores the persistence
winner on its own optimistic input. "persistent" uses that identical mask on
the actual log. "persistent_ties" counts all persistence minimizers.
"persistent_oracle" retrospectively chooses the best true ratio among those
masks. Its regret is a lower bound across persistence-optimal tie breaks.
Regret is cost per detection divided by the corresponding
winner's cost per detection, minus one. Ratios are floats for display only.
Zero detections give null cost and regret. With no dense detection there is
no finite winner and no optimality or certificate comparison.
"""

from fractions import Fraction
from typing import NamedTuple

import numpy as np
from runs import Support

H = 16
GRID = tuple(range(H + 1))
SIZE = 1 << (H - 1)
ALL = np.arange(SIZE)
DENSE = SIZE - 1


def _mask(steps):
    return sum(1 << (t - 1) for t in steps if 0 < t < H)


PERIODS = {d: _mask(range(d, H, d)) for d in range(1, H + 1)}
PERIODIC = np.array(sorted(set(PERIODS.values())))


def _steps(mask):
    return [0, *(t for t in range(1, H) if mask & (1 << (t - 1))), H]


class _Totals(NamedTuple):
    intervals: np.ndarray
    checks: np.ndarray
    solves: np.ndarray


def _totals(bits):
    """All schedules in O(n H + H 2^(H-1)) time, O(n H + 2^(H-1)) space."""
    # After zero, a row survives the selected interior checks iff its
    # interior success mask is a subset of the complement of the schedule.
    live = bits[~bits[:, 0]]
    codes = live[:, 1:H] @ (1 << np.arange(H - 1))
    counts = np.stack([np.bincount(group, minlength=SIZE) for group in (codes, codes[~live[:, H]])])
    # Subset zeta transform, once for all survivors and once for H misses.
    for k in range(H - 1):
        half = 1 << k
        view = counts.reshape(2, -1, 2 * half)
        view[:, :, half:] += view[:, :, :half]
    survivors, failures = counts[:, ::-1]
    intervals = np.empty(SIZE, dtype=np.int64)
    checks = np.empty_like(intervals)
    intervals[0], checks[0] = H * len(live), len(bits) + len(live)
    for t in range(1, H):
        # Append the latest interior visit t. New detections trade their H
        # visit for t. Only paths still alive after t pay an extra check.
        k = 1 << (t - 1)
        after = slice(k, 2 * k)
        intervals[after] = intervals[:k] - (H - t) * (survivors[:k] - survivors[after])
        checks[after] = checks[:k] + survivors[after]
    return _Totals(intervals, checks, len(bits) - failures)


def _prices(totals, n, a, v):
    # If either product in a ratio comparison could overflow int64, use
    # arbitrary-precision arithmetic for *all* work and cross-products.
    if n * n * (H * a + (H + 1) * v) > np.iinfo(np.int64).max:
        return totals.intervals.astype(object) * a + totals.checks.astype(object) * v
    return totals.intervals * a + totals.checks * v


def _best(work, solves, choices, start):
    """Exact fractional minimization. choices sorted, start finite and feasible."""
    w = work[choices]
    s = solves[choices].astype(work.dtype, copy=False)
    while True:
        residual = w * int(solves[start]) - s * int(work[start])
        idx = int(residual.argmin())
        start = int(choices[idx])
        if residual[idx] == 0:
            return start
        # A negative minimum has positive detections and strictly smaller ratio.


def _compare(bits, hits, actual, optimistic, a, v):
    if any(type(x) is not int or x <= 0 for x in (a, v)):
        raise ValueError("Expected positive integer prices per interval and check")
    n = len(bits)
    ref = _mask(set(hits) - {None})
    successes = int(actual.solves[ref])
    work = _prices(actual, n, a, v)
    predicted = _prices(optimistic, n, a, v)
    winner = imputed = single = subset = periodic = count = available = None
    tied_count = tied_oracle = None
    if successes:
        winner = _best(work, actual.solves, ALL, ref)
        imputed = int(predicted.argmin())  # Persistence preserves every dense detection.
        tied = ALL[predicted == predicted[imputed]]
        tied_count = len(tied)
        finite_ties = tied[actual.solves[tied] > 0]
        tied_oracle = (
            _best(work, actual.solves, finite_ties, int(finite_ties[0]))
            if len(finite_ties)
            else imputed
        )
        subset = _best(work, actual.solves, ALL[(ALL & ref) == ALL], ref)
        periodic = _best(work, actual.solves, PERIODIC, DENSE)
        removals = sorted(ref ^ (1 << (t - 1)) for t in _steps(ref)[1:-1])
        if removals:
            finite = next((m for m in removals if actual.solves[m]), None)
            single = removals[0] if finite is None else _best(work, actual.solves, removals, finite)
        model = Support(GRID, hits, a, v)
        misses = {
            (i, model.succ[t])
            for i, t in enumerate(hits)
            if t not in (None, 0, H) and not bits[i, model.succ[t]]
        }
        available = len(misses)
        witness = model.minimum_immediate(misses)
        if witness is not None:
            count = len(witness)

    def summary(mask, *, impute=False):
        if mask is None:
            return None
        table, costs, optimum = (
            (optimistic, predicted, imputed) if impute else (actual, work, winner)
        )
        w, s = int(costs[mask]), int(table.solves[mask])
        regret = None
        if s:
            denom = s * int(costs[optimum])
            regret = (w * int(table.solves[optimum]) - denom) / denom
        return {
            "mask": mask,
            "steps": _steps(mask),
            "intervals": int(table.intervals[mask]),
            "checks": int(table.checks[mask]),
            "work": w,
            "solves": s,
            "lost": successes - s,
            "cost": w / s if s else None,
            "regret": regret,
        }

    def beats(left, right):
        return int(work[left]) * int(actual.solves[right]) < int(work[right]) * int(
            actual.solves[left]
        )

    single_gain = single is not None and beats(single, ref)
    support_ok = None if not successes else not beats(winner, ref)
    certified = None if not successes else count is not None
    if certified and not support_ok:
        raise ArithmeticError("Immediate certificate contradicted by full-log comparison")
    return {
        "n": n,
        "a": a,
        "v": v,
        "reference": summary(ref),
        "winner": summary(winner),
        "persistent": summary(imputed),
        "imputed": summary(imputed, impute=True),
        "persistent_ties": tied_count,
        "persistent_oracle": summary(tied_oracle),
        "single": summary(single),
        "best_subset": summary(subset),
        "periodic": summary(periodic),
        "four": summary(PERIODS[4]),
        "dense": summary(DENSE),
        "support_optimal": support_ok,
        "persistent_optimal": None if not successes else not beats(winner, imputed),
        "same_mask": None if not successes else winner == imputed,
        "single_improves": None if not successes else single_gain,
        "nonlocal": None if not successes else not support_ok and not single_gain,
        "joint_deletion": None if not successes else beats(subset, ref) and not single_gain,
        "immediate_certified": certified,
        "immediate_count": count,
        "immediate_available": available,
    }


def _input_tables(bits):
    rows = np.asarray(bits)
    if rows.ndim != 2 or not len(rows) or rows.shape[1] != H + 1 or rows.dtype != bool:
        raise ValueError("Expected at least one row of 17 Boolean checks")
    hits = [int(row.argmax()) if row.any() else None for row in rows]
    actual = _totals(rows)
    optimistic = _totals(np.logical_or.accumulate(rows, axis=1))
    return rows, hits, actual, optimistic


def _boundary(totals, ref, n):
    # Divide residual by a. Only negative slopes can limit the support.
    # Compare exact rational roots by cross-products, even for large n.
    if n**4 * H * (H + 1) > np.iinfo(np.int64).max:
        totals = _Totals(*(x.astype(object) for x in totals))
    u, c, s = totals
    intercept = u * s[ref] - u[ref] * s
    decline = c[ref] * s - c * s[ref]
    rivals = ALL[decline > 0]
    if not len(rivals):
        return None, None
    mask = _best(intercept, decline, rivals, int(rivals[0]))
    ratio = Fraction(int(intercept[mask]), int(decline[mask]))
    return [ratio.numerator, ratio.denominator], mask


def boundaries(bits):
    """Maximum v/a supporting B, inclusive. None limit means unbounded.

    The accompanying mask ties B at that limit and beats it strictly above.
    Returns global None if even the full grid never detects a hit.
    """
    rows, hits, actual, optimistic = _input_tables(bits)
    ref = _mask(set(hits) - {None})
    if not actual.solves[ref]:
        return None
    result = {}
    for key, table in (("actual", actual), ("persistent", optimistic)):
        result[key], result[key + "_mask"] = _boundary(table, ref, len(rows))
    return result


def analyze_many(bits, prices):
    """Return one result per (a,v) pair, reusing both tables.

    nonlocal means some schedule beats B but no single deletion does.
    joint_deletion additionally requires a strict winner among submasks of B.
    immediate_count is minimum only within the next-support disclosure family.
    """
    rows, hits, actual, optimistic = _input_tables(bits)
    return [_compare(rows, hits, actual, optimistic, a, v) for a, v in prices]


def analyze(bits, a, v):
    """Single-price version of analyze_many."""
    return analyze_many(bits, [(a, v)])[0]
