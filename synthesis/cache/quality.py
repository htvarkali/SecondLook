"""Small rational reference for QUALITY.md. Exact arithmetic, no timing or data."""
from fractions import Fraction as F
from itertools import combinations
from math import comb

ALPHA = F(1, 100)


def power(size, allowance, errors, seen, alpha=ALPHA, randomized=True):
    """Upper hypergeometric tail at the largest allowable exact level."""
    if not (0 <= seen <= size and 0 <= errors <= size and 0 <= alpha < 1):
        raise ValueError("Invalid population, sample or cap")
    if allowance < 0:
        return F(1)
    null = min(size, allowance)
    level, result = F(alpha), F(0)
    for x in range(seen, -1, -1):
        def mass(k):
            return F(comb(k, x) * comb(size-k, seen-x), comb(size, seen))
        p = mass(null)
        if p > level:
            if randomized:
                result += mass(errors) * level / p
            break
        result += mass(errors)
        level -= p
    return result


def uniform_floor(edges, caps):
    """Lower price for any uniform screen, including adaptive lengths.

    edges[u,v] is a lower price for the incremental chunk after u and through v.
    caps gives the upper cumulative power at each interior vertex. The graph
    is complete and increasing, and every first choice obeys its own risk cap.
    """
    if not edges:
        raise ValueError("Missing prices")
    end = max(v for _, v in edges)
    grid = sorted(caps)
    vertices = [0, *grid, end]
    if end <= 0 or any(not 0 < v < end for v in grid):
        raise ValueError("Caps must be at positive interior lengths")
    if len(edges) != comb(len(vertices), 2) or any(
        edge not in edges for edge in combinations(vertices, 2)
    ):
        raise ValueError("Prices and caps must describe the same complete increasing graph")
    levels = [F(0)] + [caps[v] for v in grid] + [F(1)]
    if levels != sorted(levels) or any(v < 0 for v in edges.values()):
        raise ValueError("Nonmonotone caps or negative price")
    best = edges[0, end]
    for i, first in enumerate(grid):
        dist = {first: edges[0, first]}
        for v in grid[i+1:] + [end]:
            dist[v] = min(cost + edges[u, v] for u, cost in dist.items())
        reward = gain = F(0)
        for j in range(len(grid)-1, i-1, -1):
            v = grid[j]
            reward = max(reward, dist[end] - dist[v])
            gain += reward * (caps[v] - (caps[grid[j-1]] if j > i else 0))
        best = min(best, dist[end]-gain)
    return best


def lower_hull(curve):
    """Adjacent slopes along the lower convex envelope are strictly increasing."""
    hull = []
    for x, y in sorted(curve.items()):
        while len(hull) >= 2:
            a, b = hull[-2]
            c, d = hull[-1]
            if (d-b)*(x-c) < (y-d)*(c-a):
                break
            hull.pop()
        hull.append((x, y))
    return hull


def robust_credit(curves, weights, capture):
    """Minimum weighted reward over mixtures with at least 'capture' errors caught.

    Weights are expected occurrences per start, not normalized probabilities.
    """
    if curves.keys() != weights.keys():
        raise ValueError("Curves and weights must have identical strata")
    total = mass = F(0)
    segments = []
    for key, curve in curves.items():
        w = weights[key]
        if w < 0 or not curve:
            raise ValueError("Expected nonnegative weights and nonempty score curves")
        hull = lower_hull(curve)
        total += w * hull[0][1]
        mass += w * hull[0][0]
        for (x, y), (u, v) in zip(hull, hull[1:]):
            segments.append((F(v-y, u-x), w*(u-x)))
    for slope, length in sorted(segments):
        take = length if slope < 0 else min(length, max(0, capture-mass))
        total += slope*take
        mass += take
    if mass < capture:
        raise ValueError("Infeasible mean capture")
    return total


def example(capture=F(39), ranked_alpha=ALPHA):
    """One fee per chunk. Uniform policies retain the full ALPHA risk budget."""
    size, allowance, group, draw = 40, 10, 10, 12
    grid = range(1, size)
    edges = {(i, j): j-i+1 for j in range(1,size+1) for i in range(j)}
    failures = (12, 14)
    weights = dict.fromkeys(failures, F(2))
    curves = {k: {c: (size-group-draw+1)*power(
        size-group, allowance-c, k-c, draw, alpha=ranked_alpha, randomized=False)
        for c in range(max(0, k-(size-group)), min(k,group)+1)} for k in failures}
    floors = {k: uniform_floor(edges, {
        n: power(size,allowance,k,n) if k>allowance else ALPHA for n in grid})
        for k in (*failures,allowance)}
    uniform = 50+floors[allowance]+sum(weights[k]*floors[k] for k in failures)
    credit = robust_credit(curves,weights,capture)
    ranked = 50+5*(size+2)-credit
    margin = F(97,100)*(1-ranked_alpha)*uniform-ranked
    return dict(uniform=uniform, credit=credit, ranked=ranked, margin=margin)


def campaign(capture, ranked_alpha):
    """First positive J meeting the simpler sufficient test in the example."""
    values = example(capture, ranked_alpha)
    beta = F(97, 100) * (1-ranked_alpha)
    if values["margin"] <= 0:
        raise ValueError("No campaign meets the simpler test for these inputs")
    starts = 1 + (515 - beta*510) // values["margin"]
    ranked = (515 + starts*values["ranked"]) / (2 + (1-ranked_alpha)*starts)
    uniform = (510 + starts*values["uniform"]) / (2 + starts)
    return starts, ranked, uniform


if __name__ == "__main__":
    for name, value in example().items():
        print(f"{name} = {value} ({float(value):.8f})")
    for cap in (ALPHA, F(0)):
        for mass in (F(39), F(198, 5)):
            starts, ranked, uniform = campaign(mass, cap)
            print(f"M={mass}, ranked cap={cap}, later starts={starts}, "
                  f"ranked upper={float(ranked):.8f}, uniform lower={float(uniform):.8f}")
