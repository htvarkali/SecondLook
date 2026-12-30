"""Choose validation times on training paths, then protect first hits on a separate split."""
from collections import Counter
from fractions import Fraction
from .training import GRID
from .censored import solve
from .envelope import schedule_totals
import numpy as np

INTERIOR = sorted(GRID - {0, 80})
ARMS = ("Original", "Dense", "End", "Tail", "BestMask", "Repaired", "Adaptive", "Robust")


def rate_choice(rows):
    """Optimize time per success on all historical pilots, including failures."""
    choices = []
    for rate in sorted({r["lr"] for r in rows}):
        subset = [r for r in rows if r["lr"] == rate]
        successes = sum(r["hit"] is not None for r in subset)
        if successes:
            choices.append((Fraction(sum(r["elapsed_ns"] for r in subset), successes), rate))
    if not choices:
        raise ValueError("No pilot successes")
    return min(choices)[1]


def optimize(paths, update_ns, check_ns):
    """Score every subset of the 15 optional points on complete, possibly nonmonotone paths."""
    minimum = None
    winner = None
    for mask, (steps, checks, hits, _) in enumerate(schedule_totals(paths)):
        if not hits:
            continue
        cost = steps * update_ns + checks * check_ns
        # Traverse in mask order for deterministic ties. Use integer cross-products.
        if minimum is None or cost * minimum[1] < minimum[0] * hits:
            minimum, winner = (cost, hits), mask
    if winner is None:
        return sorted(GRID)
    return [0] + [t for j,t in enumerate(INTERIOR) if winner & (1 << j)] + [80]


def quantile(values, maximum):
    """Upper conformal order statistic at alpha = 1/20. A missing rank means full repair."""
    m = len(values)
    k = (19*(m+1)+19)//20
    return maximum if k > m else sorted(values)[k-1]


def deficit(t, stats):
    if t in (0, 80):
        return 0
    return 320 - sum(pair[1] for pair in stats[t-5:t])


def repair(base, order, hits):
    need = [0 if t in base else order.index(t)+1 for t in hits]
    return sorted(set(base).union(order[:quantile(need,len(order))]))


def fit(paths, calibration):
    # The full development runs give common integer prices, including fractional setup cost.
    update = round(float(np.median([(r["elapsed_ns"]-r["validation_ns"])/80 for r in paths])))
    check = round(float(np.median([r["validation_ns"]/17 for r in paths])))
    base = optimize(paths, update, check)
    robust = solve([r["hit"] for r in paths], sorted(GRID), update, check)
    counts = Counter(r["hit"] for r in paths)
    order = sorted(GRID - set(base), key=lambda t:(-counts[t], -t))
    successes = [r for r in calibration if r["hit"] is not None]
    hits = [r["hit"] for r in successes]
    scores = [deficit(r["hit"], r["stats"]) for r in successes]
    return dict(update_ns=update, check_ns=check, best=base, robust=robust, order=order,
                repaired=repair(base, order, hits),
                tail=repair([0,80], INTERIOR[::-1], hits),
                deficit=quantile(scores,320), calibration_hits=len(hits))


def measure_all(t, stats, previous):
    return True


def deploy(spec, arm):
    if arm in ("Original","Dense"):
        return None
    if arm == "End":
        return frozenset((0,80))
    if arm == "Adaptive":
        threshold = spec["deficit"]
        return lambda t, stats, previous: deficit(t, stats) <= threshold
    return frozenset(spec[{"Tail":"tail", "BestMask":"best", "Repaired":"repaired", "Robust":"robust"}[arm]])
