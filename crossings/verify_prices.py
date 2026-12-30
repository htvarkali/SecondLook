"""Check all reported exact sensitivity regions by direct replay and a survivor DP.

Run python -B verify_prices.py paths.jsonl regions.jsonl. Only standard library
modules and the independent dynamic program in confirm.py are used.
"""

import json
import sys
from collections import Counter
from fractions import Fraction
from math import inf
from pathlib import Path

from confirm import CELLS, H, N, best_gap, price, ranges


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def replay(masks, times):
    """Pay a check on every surviving start. Count all work through the horizon."""
    alive = (1 << N) - 1
    updates = checks = last = 0
    for t in times:
        updates += (t - last) * alive.bit_count()
        checks += alive.bit_count()
        alive &= ~masks[t]
        last = t
    return updates, checks, N - alive.bit_count()


def boundary(masks, support, pair, rival, tag):
    u, v, s = replay(masks, support)

    def gap(a, c):
        return best_gap(masks, a, c, u * a + v * c, s)

    # Every schedule's cross-multiplied gap is affine in the check price.
    verify(gap(1, 0) == 0, f"Fails at zero {tag}")
    if pair is None:
        verify(rival is None and gap(0, 1) == 0, f"Invalid unbounded claim {tag}")
        return inf
    p, q = pair
    verify(p >= 0 and q > 0 and 0 <= rival < 1 << (H - 1), f"Invalid bound or mask {tag}")
    schedule = [0] + [t for t in range(1, H) if rival & (1 << (t - 1))] + [H]
    ru, rv, rs = replay(masks, schedule)
    # This rival must tie at p/q and improve strictly at every higher ratio.
    slope = rv * s - v * rs
    verify(rs > 0 and slope < 0 and q * (ru * s - u * rs) + p * slope == 0, f"Bad witness {tag}")
    verify(gap(q, p) == 0 and gap(q, p + 1) < 0, f"Wrong boundary {tag}")
    return Fraction(p, q)


def panel(paths, k, record, ratio, tag, totals):
    hits = [next((t for t, x in enumerate(path) if x >= k), H + 1) for path in paths]
    if min(hits) > H:
        verify(record is None, f"Unexpected detection {tag}")
        return "no_hit", None
    support = sorted({0, H, *(h for h in hits if h <= H)})
    verify(
        record
        and record["support"] == support
        and record["detections"] == sum(h <= H for h in hits),
        f"Bad support {tag}",
    )
    follow = dict(zip(support, support[1:]))
    full = [sum(1 << i for i, path in enumerate(paths) if path[t] >= k) for t in range(H + 1)]
    first = [sum(1 << i for i, h in enumerate(hits) if t >= h) for t in range(H + 1)]
    immediate = first.copy()
    for i, h in enumerate(hits):
        if 0 < h < H and paths[i][follow[h]] < k:
            immediate[follow[h]] &= ~(1 << i)
    costs = []
    for mode, masks in (("first", first), ("next", immediate), ("full", full)):
        value = boundary(masks, support, record[mode], record[mode + "_rival"], (tag, mode))
        totals["infinite" if value == inf else "finite"] += 1
        costs.append(value)
    lo, mid, hi = costs
    verify(lo <= mid <= hi, f"Nested completion error {tag}")
    status = (
        "first_only"
        if ratio <= lo
        else "immediate"
        if ratio <= mid
        else "outside"
        if ratio <= hi
        else "suboptimal"
    )
    return status, (mid, hi)


def audit(rows, regions):
    totals = Counter()
    verify(len(rows) == N * len(CELLS), "Incomplete cohort")
    index = {}
    for region in regions:
        cell = region["task"], region["model"]
        verify(cell in CELLS and 1 <= region["start"] <= region["end"] <= 1000, "Invalid region")
        for k in range(region["start"], region["end"] + 1):
            verify((cell, k) not in index, "Region overlap")
            index[cell, k] = region
    verify(len(index) == 1000 * len(CELLS), "Incomplete threshold coverage")
    for cell in CELLS:
        group = [r for r in rows if (r["task"], r["model"]) == cell]
        verify(len(group) == N, "Wrong cell size")
        ratio = Fraction(price(group, "a_ns", H + 1), price(group, "update_ns", H))
        counts = Counter()
        common = []
        for k in range(1, 1001):
            region = index[cell, k]
            verify(Fraction(*region["measured_ratio"]) == ratio, "Incorrect measured ratio")
            windows = []
            for letter in ("a", "b"):
                paths = [r[letter + "_hits"] for r in group]
                status, window = panel(paths, k, region[letter], ratio, (cell, k, letter), totals)
                verify(status == region[letter + "_status"], f"Wrong status {cell} {k} {letter}")
                if window and window[0] < window[1]:
                    windows.append(window)
                    counts[letter] += 1
            # Outside disclosures are necessary on (next, full], open on the left.
            overlap = len(windows) == 2 and max(w[0] for w in windows) < min(w[1] for w in windows)
            if len(windows) == 2:
                counts["both_individually"] += 1
            if overlap:
                common.append(k)
            verify(overlap == region["common"], f"Disputed overlap {cell} {k}")
        print(
            *cell,
            "A",
            counts["a"],
            "B",
            counts["b"],
            "both individually",
            counts["both_individually"],
            "common price",
            len(common),
            ranges(common),
        )
    print(len(regions), "regions,", len(index), "cell-threshold pairs,", dict(totals))


def read(filename):
    return [json.loads(line) for line in Path(filename).read_text(encoding="utf-8").splitlines()]


if __name__ == "__main__":
    audit(read(sys.argv[1]), read(sys.argv[2]))
