"""Certificates for first-hit monitoring. Pure integer arithmetic, no learning libraries."""

from functools import lru_cache
from typing import NamedTuple


class Separation(NamedTuple):
    gap: int  # S_B W_A - W_B S_A
    schedule: tuple
    states: int
    edges: int


class Problem:
    """Time values are grid coordinates. An absent dense hit is None."""

    def __init__(self, grid, hits, update, check):
        grid, hits = tuple(grid), tuple(hits)
        if (
            len(grid) < 2
            or grid[0] != 0
            or any(type(t) is not int for t in grid)
            or tuple(sorted(set(grid))) != grid
        ):
            raise ValueError("Expected increasing integer times from zero")
        if any(type(t) is not int or t <= 0 for t in (update, check)):
            raise ValueError("Prices must be positive integers")
        if any(h is not None and (type(h) is not int or h not in grid) for h in hits):
            raise ValueError("Hit outside grid")
        self.grid, self.hits = grid, hits
        self.update, self.check = update, check
        self.support = tuple(sorted({0, grid[-1]} | (set(hits) - {None})))
        self.solves = len(hits) - hits.count(None)
        if not self.solves:
            raise ValueError("The reference must detect at least one path")
        self.late = {t: sum(1 << i for i, h in enumerate(hits) if h is None or h > t) for t in grid}
        self.work = len(hits) * check + sum(
            self.charge(p, q) * self.late[p].bit_count()
            for p, q in zip(self.support, self.support[1:])
        )

    def charge(self, p, q):
        return (q - p) * self.update + self.check

    def checked(self, cells):
        cells = frozenset(cells)
        for i, t in cells:
            if (
                type(i) is not int
                or not 0 <= i < len(self.hits)
                or type(t) is not int
                or t not in self.late
                or self.hits[i] is None
                or self.hits[i] >= t
            ):
                raise ValueError("Expected (row index, time) strictly after first hit")
        return cells

    def separate(self, negatives):
        """Find a strictly winning rival if one exists. Ties use the earliest tuple."""
        missed = dict.fromkeys(self.grid, 0)
        for i, t in self.checked(negatives):
            missed[t] |= 1 << i
        # At p, late[p] is fixed. Only survivors with a disclosed miss vary.
        layer = {t: {} for t in self.grid}
        layer[0][0] = (len(self.hits) * self.check, (0,))
        edges = 0
        for j, p in enumerate(self.grid[:-1]):
            for unresolved, (work, prefix) in layer[p].items():
                live = self.late[p] | unresolved
                count = live.bit_count()
                for q in self.grid[j + 1 :]:
                    edges += 1
                    state = live & missed[q]
                    candidate = (work + count * self.charge(p, q), prefix + (q,))
                    if state not in layer[q] or candidate < layer[q][state]:
                        layer[q][state] = candidate
        gap, schedule = min(
            (self.solves * w - self.work * (self.solves - u.bit_count()), a)
            for u, (w, a) in layer[self.grid[-1]].items()
        )
        return Separation(gap, schedule, sum(map(len, layer.values())), edges)

    def frontier(self, schedule, negatives):
        """Undisclosed post-hit cells where this rival currently stops."""
        result = set()
        for i, h in enumerate(self.hits):
            if h is None:
                continue
            for t in schedule:
                if t >= h and (i, t) not in negatives:
                    if t > h:
                        result.add((i, t))
                    break
        return frozenset(result)


def transversal(clauses, prices=None):
    """Exact minimum hitting set. Exponential in general. No empty clauses."""

    def rank(s):
        value = len(s) if prices is None else sum(prices[c] for c in s)
        return value, sorted(s)

    @lru_cache(None)
    def visit(active):
        if not active:
            return frozenset()
        first = min(active, key=lambda i: (len(clauses[i]), i))
        options = (
            visit(tuple(j for j in active if bit not in clauses[j])) | {bit}
            for bit in sorted(clauses[first])
        )
        return min(options, key=rank)

    return visit(tuple(range(len(clauses))))


def minimum(problem, actual_negatives):
    """Retrospective minimum certificate, or None with a winning rival."""
    actual = problem.checked(actual_negatives)
    clauses = []
    while True:
        proposed = transversal(clauses)
        best = problem.separate(proposed)
        if best.gap == 0:
            return proposed, clauses, best
        cut = problem.frontier(best.schedule, proposed) & actual
        if not cut:
            return None, clauses, best
        clauses.append(cut)


def discover(problem, missed):
    """Acquire disjoint frontier batches. The only access to the hidden log is missed(i,t)."""
    asked, known, batches = set(), set(), []
    while True:
        best = problem.separate(known)
        if best.gap == 0:
            return frozenset(known), batches, best
        batch = problem.frontier(best.schedule, known) - asked
        if not batch:
            return None, batches, best
        batches.append(batch)
        asked.update(batch)
        known.update((i, t) for i, t in sorted(batch) if missed(i, t))
