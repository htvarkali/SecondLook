"""Local tests for certifying a support schedule from censored first-hit records.

All prices and residuals use exact arithmetic. A known miss is a (row, step)
pair, with zero-based row index. None denotes a dense failure. Pass positive
integer or Fraction prices. No data loading, timing or training.
"""

from collections import Counter, deque
from fractions import Fraction
from math import ceil


class _UpperEnvelope:
    """Upper hull of lines (slope, intercept, index) with increasing queries."""

    def __init__(self):
        self.lines = deque([(0, 0, 0)])

    def add(self, line):
        m, b, _ = line
        while len(self.lines) >= 2:
            p, u, _ = self.lines[-2]
            q, v, _ = self.lines[-1]
            # Keep the middle line iff its two intersection points are
            # strictly ordered. Both slope differences are positive.
            if (u - v) * (m - q) < (v - b) * (q - p):
                break
            self.lines.pop()
        self.lines.append(line)

    def best(self, x):
        while len(self.lines) >= 2:
            m, b, _ = self.lines[0]
            p, u, _ = self.lines[1]
            if m * x + b > p * x + u:
                break
            self.lines.popleft()
        m, b, i = self.lines[0]
        return m * x + b, i


class Support:
    def __init__(self, grid, hits, update=1, check=1):
        g = self.grid = tuple(sorted(grid))
        self.hits = tuple(hits)
        self._steps = frozenset(g)
        if len(g) < 2 or len(set(g)) != len(g) or g[0] != 0 or any(type(t) is not int for t in g):
            raise ValueError("Expected distinct integer steps starting at 0")
        if set(self.hits).difference(g, [None]) or not any(t is not None for t in self.hits):
            raise ValueError("Expected first hits on the grid and at least one detection")
        if any(not isinstance(c, (int, Fraction)) or c <= 0 for c in (update, check)):
            raise ValueError("Prices must be positive integers or fractions")
        self.a, self.v = Fraction(update), Fraction(check)
        counts = Counter(self.hits)
        self.s = tuple(t for t in g if t in (0, g[-1]) or counts[t])
        self.n = tuple(counts[t] for t in self.s)
        self.N = sum(self.n)
        self.q = (
            self.a * (sum(t * h for t, h in zip(self.s, self.n)) + g[-1] * counts[None])
            + self.v * (sum(i * h for i, h in enumerate(self.n, 1)) + len(self.s) * counts[None])
        ) / self.N
        self.later = []
        self.gap = {}
        self.succ = {}
        remaining = len(self.hits)
        indices = {t: i for i, t in enumerate(g)}
        for i, (t, h) in enumerate(zip(self.s, self.n)):
            remaining -= h
            self.later.append(remaining)
            if i + 1 < len(self.s):
                u = self.s[i + 1]
                self.succ[t] = u
                if g[indices[t] + 1] < u:
                    self.gap[i] = g[indices[t] + 1]

    def _known(self, negatives):
        cells = set(negatives)
        for row, t in cells:
            if (
                not 0 <= row < len(self.hits)
                or t not in self._steps
                or self.hits[row] is None
                or t <= self.hits[row]
            ):
                raise ValueError("Only post-hit misses may be disclosed")
        return cells

    def immediate(self, negatives):
        """Negative cells at each interior first hit's next support point."""
        return {
            (row, t)
            for row, t in self._known(negatives)
            if self.hits[row] != 0 and self.succ.get(self.hits[row]) == t
        }

    def tests(self):
        """Yield l, r, optional insertion, constant, slope.

        The isolated competitor's residual gap is constant + slope * m_r,
        where m_r counts disclosed misses one support step after origin r.
        Indices are in self.s, the support grid. O(len(self.s)**2) operations.
        """
        s, a, v = self.s, self.a, self.v
        for r in range(1, len(s) - 1):
            base = mass = 0
            penalty = self.q if r + 2 == len(s) else v + a * (s[r + 2] - s[r + 1])
            for l in range(r, 0, -1):
                mass += self.n[l]
                base += a * (s[r + 1] - s[l]) * self.n[l] - v * self.later[l]
                yield l, r, None, base, penalty
                if r in self.gap:
                    # Recover the whole block just before the next support.
                    z = self.gap[r]
                    yield l, r, z, base - a * (s[r + 1] - z) * mass + v * self.later[r], 0
                if r + 1 in self.gap:
                    # Recover disclosed failures just after the next support.
                    z = self.gap[r + 1]
                    yield l, r, z, base + v * self.later[r + 1], v + a * (z - s[r + 1])

    def critical_tests(self):
        """Yield one minimum-constant test per (ending, insertion) in linear work.

        F_j(x) sums a*(x-s_i)*n_i - v*L_i from i=1 to j. Every block cost
        is F_r(x)-F_(l-1)(x), up to terms independent of l. The hull holds
        the prefix lines j<r. The chosen l gives an actual competitor.
        """
        hull = _UpperEnvelope()
        m = b = 0
        s, a, v = self.s, self.a, self.v
        for r in range(1, len(s) - 1):
            m += a * self.n[r]
            b -= a * s[r] * self.n[r] + v * self.later[r]
            if r in self.gap:
                z = self.gap[r]
                value, j = hull.best(z)
                yield j + 1, r, z, m * z + b - value + v * self.later[r], 0
            value, j = hull.best(s[r + 1])
            base = m * s[r + 1] + b - value
            penalty = self.q if r + 2 == len(s) else v + a * (s[r + 2] - s[r + 1])
            yield j + 1, r, None, base, penalty
            if r + 1 in self.gap:
                z = self.gap[r + 1]
                yield j + 1, r, z, base + v * self.later[r + 1], v + a * (z - s[r + 1])
            hull.add((m, b, r))

    def certify(self, negatives):
        """Exact iff all disclosed misses are immediate. Returns a bad mask on failure."""
        cells = self._known(negatives)
        if any(t != self.succ[self.hits[i]] for i, t in cells):
            raise ValueError("Use only next-support disclosures for the run criterion")
        m = Counter(self.hits[i] for i, t in cells)
        for l, r, z, base, slope in self.critical_tests():
            if base + slope * m[self.s[r]] < 0:
                mask = self.s[:l] + self.s[r + 1 :]
                return False, tuple(sorted((*mask, z))) if z is not None else mask
        return True, None

    def minimum_immediate(self, available):
        """Smallest sufficient subset of the immediate disclosures, or None."""
        pool = {}
        candidates = self.immediate(available)
        for i, h in enumerate(self.hits):
            t = self.succ.get(h)
            if (i, t) in candidates:
                pool.setdefault(h, []).append((i, t))
        required = Counter()
        for _, r, _, base, slope in self.critical_tests():
            if base < 0:
                if not slope:
                    return None
                h = self.s[r]
                required[h] = max(required[h], ceil(-base / slope))
                if required[h] > len(pool.get(h, ())):
                    return None
        return {pair for h, k in required.items() for pair in pool[h][:k]}

    def singleton_lower(self, available):
        """Sum exact minimum disclosures for isolated single deletions.

        Any post-hit misses may be available. None means at least one
        deletion cannot be blocked, even with all the available disclosures.
        """
        cells = self._known(available)
        needed = 0
        for i in range(1, len(self.s) - 1):
            t = self.s[i]
            succ = self.s[i + 1 :]
            deficit = self.v * self.later[i] - self.a * (succ[0] - t) * self.n[i]
            if deficit <= 0:
                continue
            # For this deletion a row matters only through its disclosed
            # failure prefix along the retained support successors.
            best = {0: 0}
            for row, h in enumerate(self.hits):
                if h != t:
                    continue
                penalties = [0]
                for j, u in enumerate(succ, 1):
                    if (row, u) not in cells:
                        break
                    if j == len(succ):
                        penalties.append(self.a * (u - succ[0]) + self.v * (j - 1) + self.q)
                    else:
                        penalties.append(self.a * (succ[j] - succ[0]) + self.v * j)
                updated = {}
                for k, value in best.items():
                    for j, added in enumerate(penalties):
                        updated[k + j] = max(updated.get(k + j, 0), value + added)
                best = updated
            cost = min((k for k, value in best.items() if value >= deficit), default=None)
            if cost is None:
                return None
            needed += cost
        return needed


def certificate_bounds(grid, hits, update, check, available):
    """Lower count and constructive upper witness for unrestricted disclosures.

    The upper witness is minimum among next-support disclosures. The separate
    lower-bound knapsack has no linear-time claim.
    """
    model = Support(grid, hits, update, check)
    pool = model._known(available)
    lower = model.singleton_lower(pool)
    upper = model.minimum_immediate(pool)
    if upper is not None:
        if lower is None or lower > len(upper) or not model.certify(upper)[0]:
            raise ArithmeticError("Inconsistent bounds")
    return lower, upper
