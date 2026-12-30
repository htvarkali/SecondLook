"""Search over deterministic two-prefix rules. Development counts only."""

import json
from collections import namedtuple
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np
from ceiling import _bridge
from optimizer import risk
from scipy.stats import hypergeom as h

N = 6000
GRID = range(512, N, 512)
BASE = Path(__file__).resolve().parents[1] / "late/calibration"
Rule = namedtuple("Rule", "grid cuts prob saved looks misses")


def paths(task, p):
    vals = []
    for line in (BASE / "paths.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["task"] == task:
            for k in row["counts"][p["start"] // 10 - 1 :]:
                vals.append(k)
                if k >= p["target"]:
                    break
    return np.array(vals)


def search(v, t):
    x = np.arange(t + 1)

    def masses(b):
        p = h.pmf(x[:, None], N, v[None, :], b)
        return np.column_stack(
            [h.pmf(x, N, t, b), p[:, v < t].sum(axis=1), p[:, v >= t].sum(axis=1)]
        )

    p = {b: masses(b) for b in GRID}
    q = {b: p[b].cumsum(axis=0) for b in GRID}
    cap = {b: int((q[b][:, 0] <= 0.01).sum()) for b in GRID}
    for b in GRID:
        j = cap[b]
        if not j:
            continue
        z, f, s = q[b][j - 1]
        yield Rule([b], [j - 1], float(z), float((N - b) * f), len(v), float(s))
        for a in GRID:
            if a >= b:
                break
            m = cap[a]
            # P(continue at first prefix | count at second prefix).
            cont = 1 - _bridge(a, b, t)[:m, :j].cumsum(axis=0)
            z = (cont * p[b][:j, 0]).cumsum(axis=1) + q[a][:m, 0, None]
            c2 = np.sum(z <= 0.01, axis=1) - 1
            ix = np.where(c2 >= 0)[0]
            ff = (cont * p[b][:j, 1]).cumsum(axis=1)[ix, c2[ix]]
            ss = (cont * p[b][:j, 2]).cumsum(axis=1)[ix, c2[ix]]
            for k, i in enumerate(ix):
                _, f, s = q[a][i]
                yield Rule(
                    [a, b],
                    [int(i), int(c2[i])],
                    float(z[i, c2[i]]),
                    float((N - a) * f + (N - b) * ff[k]),
                    float(2 * len(v) - f - s),
                    float(s + ss[k]),
                )


def gated_risk(t, low, upper, last):
    # Count paths rejected immediately or between the two first-count cutoffs.
    prefix, second = 2560, 4096
    total = comb(N, t)
    rejected = sum(comb(prefix, x) * comb(N - prefix, t - x) for x in range(low + 1))
    for x in range(low + 1, upper + 1):
        rest = sum(
            comb(second - prefix, y - x) * comb(N - second, t - y) for y in range(x, last + 1)
        )
        rejected += comb(prefix, x) * rest
    return Fraction(rejected, total)


def select(v, t, price=250):
    candidates = list(search(v, t))
    rule = max((r for r in candidates if len(r.grid) == 2), key=lambda r: r.saved - price * r.looks)
    a, b = rule.grid
    low, last = rule.cuts
    if (a, b) != (2560, 4096):
        raise ValueError("Unexpected development grid")
    # Binary paths with first count in the paid window and second count below cutoff.
    p1 = h.pmf(np.arange(t + 1)[:, None], N, v[None, :], a)
    p2 = h.pmf(np.arange(last + 1)[:, None], N, v[None, :], b)
    reject2 = _bridge(a, b, t)[:, : last + 1] @ p2
    reject2[: low + 1] = 0
    visits = p1.copy()
    visits[: low + 1] = 0
    extra = visits.sum(axis=1).cumsum()
    gain = (N - a) * p1[: low + 1, v < t].sum() + (N - b) * reject2[:, v < t].sum(axis=1).cumsum()
    upper = low + int(np.argmax((gain - extra * price)[low:]))
    exact = gated_risk(t, low, upper, last)
    raw = risk(N, t, [a, b], [low, last])
    if not 100 * exact <= 100 * raw <= 1:
        raise ValueError("Unsupported risk")
    return dict(
        cutoffs=[low, upper, last],
        prefixes=rule.grid,
        risk=float(exact),
        ungated_risk=float(raw),
        checks=len(v),
        expected_looks=float(len(v) + extra[upper]),
        expected_images_avoided=float(gain[upper]),
    )


if __name__ == "__main__":
    for task, p in json.loads((BASE / "policy.json").read_text()).items():
        print(task, select(paths(task, p), p["target"]))
