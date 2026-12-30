"""Exact support classification at one price, using only a Boolean table."""

import numpy as np

H = 16


def _optimal(misses, n, a, v, work, solves):
    """Keep the cheapest prefix per last visit and surviving-row bitset.

    Equal states incur identical future costs and detections for any suffix.
    No schedule detects more than support, so prefixes already costing at
    least its work can never win. Try the mandatory horizon at each state.
    """
    layers = [{} for _ in range(H)]
    layers[0][misses[0]] = n * v
    for p, layer in enumerate(layers):
        for live, paid in layer.items():
            count = live.bit_count()
            total = paid + count * ((H - p) * a + v)
            if total < work:
                found = n - (live & misses[H]).bit_count()
                if total * solves < work * found:
                    return False
            for q in range(p + 1, H):
                cost = paid + count * ((q - p) * a + v)
                if cost >= work:
                    break
                state = live & misses[q]
                if cost < layers[q].get(state, work):
                    layers[q][state] = cost
    return True


def status(bits, a, v):
    """Classify a fixed interval price a and check price v, retaining ties."""
    rows = np.asarray(bits)
    if rows.shape != (16, H + 1) or rows.dtype != bool:
        raise ValueError("Expected 16 rows of 17 Boolean checks")
    if any(type(x) is not int or x <= 0 for x in (a, v)):
        raise ValueError("Expected positive integer prices")

    # One bit per row that fails this check. Under persistence a row
    # still fails exactly until its first hit.
    actual = ((1 << np.arange(len(rows))) @ ~rows).tolist()
    first = np.bitwise_and.accumulate(actual).tolist()
    solves = len(rows) - first[H].bit_count()
    if not solves:
        return "no_hit"

    # A change in the cumulative failure mask identifies a new hit group.
    # Its next support point is the only additional outcome disclosed.
    immediate = first.copy()
    work = len(rows) * v
    p = 0
    for q in range(1, H + 1):
        if first[q] == first[p] and q != H:
            continue
        work += first[p].bit_count() * ((q - p) * a + v)
        if p:
            group = first[p - 1] ^ first[p]
            immediate[q] |= group & actual[q]
        p = q

    args = len(rows), a, v, work, solves
    if _optimal(first, *args):
        return "first_only"
    if _optimal(immediate, *args):
        return "immediate"
    return "outside" if _optimal(actual, *args) else "suboptimal"
