"""Pay to continue a stored path. Revealing any prefix also reveals earlier post-hit cells."""

from typing import NamedTuple

from certify import transversal


class Outcome(NamedTuple):
    certified: bool
    endpoints: tuple
    cost: int
    width: int
    dual: int


def price_table(p, setup=0):
    """One setup per resumed path. Prices are frozen inputs, in integer cost units."""
    if type(setup) is not int or setup < 0:
        raise ValueError("Expected nonnegative integer setup cost")
    return {
        (i, t): setup + (t - h) * p.update + (j - p.grid.index(h)) * p.check
        for i, h in enumerate(p.hits)
        if h is not None
        for j, t in enumerate(p.grid)
        if t > h
    }


def offline(p, actual_negatives, setup=0):
    """Exact minimum prefix cost, via separation and weighted hitting sets."""
    costs = price_table(p, setup)
    actual = p.checked(actual_negatives)
    cuts = []
    while True:
        # On these cuts each paid deadline can shrink to the last requirement it covers.
        actions = set().union(*cuts)
        expanded = [
            frozenset((i, t) for i, t in actions if any(i == row and j <= t for row, j in cut))
            for cut in cuts
        ]
        chosen = transversal(expanded, costs)
        last = dict(chosen)
        assert len(last) == len(chosen)
        known = {c for c in actual if c[1] <= last.get(c[0], 0)}
        best = p.separate(known)
        if best.gap == 0:
            return sum(costs[c] for c in chosen), tuple(sorted(chosen))
        cut = p.frontier(best.schedule, known) & actual
        if not cut:
            return None, ()
        cuts.append(cut)


def acquire(p, missed, setup=0):
    """Online primal-dual acquisition. The callback is invoked once per acquired cell."""
    costs = price_table(p, setup)
    slack = dict(costs)
    last, negative = {}, set()
    dual = width = 0
    while True:
        best = p.separate(negative)
        if best.gap == 0:
            break
        needs = {i: t for i, t in p.frontier(best.schedule, negative) if t > last.get(i, 0)}
        if not needs:
            break
        width = max(width, len(needs))
        touched = [(i, t) for i, t in slack if i in needs and t >= needs[i]]
        step = min(slack[c] for c in touched)
        dual += step
        for c in touched:
            slack[c] -= step
        i, end = min(c for c in touched if slack[c] == 0)
        start = last.get(i, p.hits[i])
        for t in p.grid:
            if start < t <= end and missed(i, t):
                negative.add((i, t))
        last[i] = end
    spent = sum(costs[c] for c in last.items())
    assert all(slack[c] == 0 for c in last.items()) and spent <= width * dual
    return Outcome(best.gap == 0, tuple(sorted(last.items())), spent, width, dual)


def greedy(p, missed, setup=0):
    """Unprotected comparator. Buy the lowest incremental price in a frontier."""
    costs = price_table(p, setup)
    last, known = {}, set()
    while True:
        rival = p.separate(known)
        if rival.gap == 0:
            return sum(costs[c] for c in last.items()), tuple(sorted(last.items()))
        choices = [
            (costs[i, t] - costs.get((i, last.get(i)), 0), i, t)
            for i, t in p.frontier(rival.schedule, known)
            if t > last.get(i, 0)
        ]
        if not choices:
            return None, ()
        _, i, end = min(choices)
        for t in p.grid:
            if last.get(i, p.hits[i]) < t <= end and missed(i, t):
                known.add((i, t))
        last[i] = end
