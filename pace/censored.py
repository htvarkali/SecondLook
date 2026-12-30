"""Exact minimax validation schedules from dense first-hit times alone."""
from bisect import bisect_left
from collections import Counter
from fractions import Fraction
from math import lcm
from numbers import Integral


def _index(t):
    if isinstance(t, bool) or not isinstance(t, Integral):
        raise ValueError("Grid points must be integers")
    return int(t)


def _points(values):
    times = sorted(_index(t) for t in values)
    if len(times) < 2 or times[0] != 0 or len(set(times)) != len(times):
        raise ValueError("Expected distinct grid points from zero to a positive horizon")
    return times


def _inputs(hits, grid, update_ns, check_ns):
    times = _points(grid)
    counts = Counter(None if h is None else _index(h) for h in hits)
    if not counts or set(counts).difference(times, [None]):
        raise ValueError("Expected at least one path, with first hits on the grid or None")
    prices = []
    for value in (update_ns, check_ns):
        if isinstance(value, bool) or not isinstance(value, (Integral, Fraction)) or value <= 0:
            raise ValueError("Prices must be positive integers or fractions")
        prices.append(value if isinstance(value, Fraction) else Fraction(int(value)))
    scale = lcm(*(p.denominator for p in prices))
    a, v = (int(p*scale) for p in prices)
    return times, counts, a, v, scale


def _totals(counts, selected, a, v, recover):
    """Integer cost and detections for one extreme completion."""
    cost = solves = 0
    for hit, n in counts.items():
        j = len(selected)-1 if hit is None else bisect_left(selected, hit)
        if hit is not None and (recover or selected[j] == hit):
            solves += n
        else:
            j = len(selected)-1
        cost += n*(a*selected[j]+v*(j+1))
    return cost, solves


def bounds(hits, grid, schedule, update_ns, check_ns):
    """Return (best, worst) ratios. None means zero detections at that extreme."""
    times, counts, a, v, scale = _inputs(hits, grid, update_ns, check_ns)
    selected = _points(schedule)
    if selected[-1] != times[-1] or set(selected).difference(times):
        raise ValueError("Schedule must be a grid subset including zero and the horizon")

    def price(recover):
        cost, solves = _totals(counts, selected, a, v, recover)
        return Fraction(cost, solves*scale) if solves else None

    return price(True), price(False)


def _minimum(times, counts, a, v, numerator, denominator):
    """Minimize denominator*cost - numerator*solves under non-recovery."""
    n, horizon = sum(counts.values()), times[-1]
    # k selected later checks -> (integer residual, smallest interior bit mask).
    states = {0:(n*horizon*a*denominator, 0)}
    for i in range(len(times)-1, -1, -1):
        step = times[i]
        mandatory = step in (0, horizon)
        bit = 0 if mandatory else (1 << (i-1))
        updated = {} if mandatory else states.copy()
        for k, (score, mask) in states.items():
            saving = (horizon-step)*a+k*v
            delta = n*v*denominator-counts[step]*(saving*denominator+numerator)
            candidate = score+delta, mask | bit
            if k+1 not in updated or candidate < updated[k+1]:
                updated[k+1] = candidate
        states = updated
    return min(states.values())


def solve(hits, grid, update_ns, check_ns):
    """Minimize the worst ratio. Ties favor the smallest chronological bit mask."""
    times, counts, a, v, _ = _inputs(hits, grid, update_ns, check_ns)
    cost, solves = _totals(counts, times, a, v, False)
    if not solves:
        return [0, times[-1]]  # no schedule can detect a hit
    while True:
        score, mask = _minimum(times, counts, a, v, cost, solves)
        chosen = [0]+[t for j,t in enumerate(times[1:-1]) if mask & (1 << j)]+[times[-1]]
        new_cost, new_solves = _totals(counts, chosen, a, v, False)
        if (not new_solves or score > 0
                or score != new_cost*solves-cost*new_solves):
            raise ArithmeticError("Inconsistent fractional optimization")
        if score == 0:
            return chosen
        cost, solves = new_cost, new_solves
