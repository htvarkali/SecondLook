"""Exact worst-case first-hit risk over a finite grid with ties.

Rows are finite checkpoints and columns are the possible one-based ranks.
A final never-hit category is appended automatically. Pure standard library.
"""

from fractions import Fraction as F


def envelope(table, gamma=1):
    """Return the sharp risk and a maximizing histogram, including failures.

    Each probability entry must be an integer or a Fraction. Gamma bounds
    every conditional test-row probability by gamma divided by the row count.
    The chosen index must be independent of subsequent screen randomness.
    """
    table = [tuple(row) for row in table]
    if not table or not table[0] or type(gamma) not in (int, F):
        raise ValueError("Need a nonempty table and exact shift factor")
    n = len(table[0])
    if not 1 <= gamma <= n:
        raise ValueError("Shift must be in [1,n]")
    for row in table:
        if len(row) != n or any(type(v) not in (int, F) or not 0 <= v <= 1 for v in row):
            raise ValueError("Bad probability table")
    cap = F(gamma, n)
    full = 1 // cap
    remainder = 1 - full * cap
    extra = int(remainder > 0)
    # State is (number of paths placed, capped labels used, fractional label used).
    state = {(0, 0, 0): F(0)}
    parents = []
    for row in table + [(0,) * n]:
        new = {}
        back = {}
        for old, value in state.items():
            a, j, h = old
            for end in range(a, n + 1):
                size = end - a
                for d in range(max(0, full - j - (n - end)), min(size, full - j) + 1):
                    for e in range(min(size - d, extra - h) + 1):
                        if full + extra - j - d - h - e > n - end:
                            continue
                        key = end, j + d, h + e
                        probability = row[end - 1] if size else 0
                        score = value + (cap * d + remainder * e) * probability
                        if key not in new or score > new[key]:
                            new[key] = score
                            back[key] = old
        state = new
        parents.append(back)
    terminal = (n, full, extra)
    best = state[terminal]
    counts = []
    for back in reversed(parents):
        prev = back[terminal]
        counts.append(terminal[0] - prev[0])
        terminal = prev
    return best, tuple(reversed(counts))


if __name__ == "__main__":
    example = [[F(9, 100)] + [F(1, 200)] * 16 for _ in range(16)]
    for gamma in (1, F(3, 2), 2, 17):
        value, hist = envelope(example, gamma)
        print(gamma, value, float(value), hist)
