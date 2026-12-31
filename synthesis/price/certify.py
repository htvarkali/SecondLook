"""Check archived critical-price bounds in integer arithmetic.

Run from the repository root with python -B synthesis/price/certify.py.
Use --find to search for alternate multipliers and print their JSON to stdout.
Only the search uses floating point. Verification does not require its results
to be optimal. No measured times, newly sampled data or external inputs.
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WITNESS = Path(__file__).with_name("certificate.json")
N = 6000
LENGTHS = tuple(range(512, N, 512))
BARS = {"noisy100": 486, "tiny200": 117}
ARMS = {"late": "twin", "syncstudy": "fast", "readcost": "full",
        "replicate": "full", "plaincheck": "packed"}
Q = 10**9                     # integer units per probability, saving or price
M = 10**6                     # integer units per risk multiplier
CAP = Q // 100                # 1% per passing count


def pmf(total, ones, seen, size):
    """Enclose Q times each hypergeometric mass on x = 0, ..., size-1.

    The numerator counts subsets of positions for the ones. Its successive
    ratios give exact integers, including when only one count is possible.
    """
    if not (0 <= seen <= total and 0 <= ones <= total):
        raise ValueError("Invalid panel")
    low = np.zeros(size, np.int64)
    high = low.copy()
    start = max(0, ones - (total - seen))
    stop = min(ones + 1, seen + 1, size)
    den = comb(total, ones)
    num = comb(seen, start) * comb(total - seen, ones - start)
    for x in range(start, stop):
        lower, rem = divmod(Q * num, den)
        low[x], high[x] = lower, lower + bool(rem)
        num = num * (seen - x) * (ones - x) // ((x + 1) * (total - seen - ones + x + 1))
    return low, high


@lru_cache(maxsize=128)
def bridge(n, m, T):
    """Column y bounds the law of the first n bits' sum given y ones in m."""
    return np.column_stack([pmf(m, y, n, T)[1] for y in range(T)])


def mixtures(total, T, counts, lengths):
    """Return outward bounds on null, failure subprobability and full law."""
    if not (1 <= T <= total <= N and 1 <= len(counts) <= 100000):
        raise ValueError("Panel size or number of checks outside verifier bounds")
    hist, rows = Counter(counts), {}
    for n in lengths:
        if not 0 < n < total:
            raise ValueError("Invalid look length")
        null, null_up = pmf(total, T, n, T)
        fail, fail_up, all_lo = (np.zeros(T, np.int64) for _ in range(3))
        for K, weight in hist.items():
            lo, hi = pmf(total, K, n, T)
            all_lo += weight * lo
            if K < T:
                fail += weight * lo
                fail_up += weight * hi
        rows[n] = (null, null_up, fail // len(counts),
                   (fail_up + len(counts) - 1) // len(counts), all_lo // len(counts))
    return rows


def baseline(total, rows):
    """Feasible single look with conservative threshold randomization.

    The probability for the boundary atom is num / den. Each test uses
    increasing counts until the budget of upper null masses is exhausted.
    """
    best = (0, 0, 0, 0, 1)
    for n, (_, null_up, fail, _, _) in rows.items():
        left, earn, cutoff, num, den = CAP, 0, len(fail), 0, 1
        for i, (mass, good) in enumerate(zip(null_up.tolist(), fail.tolist())):
            if mass > left:
                cutoff, num, den = i, left, mass
                earn += good * num // den
                break
            earn += good
            left -= mass
        best = max(best, (earn * (total - n) // total, n, cutoff, num, den))
    return best


def upper_net(total, rows, price, multiplier):
    """Upper bound on Q times the net at price/Q with lambda=multiplier/M.

    Relax to the cap at T. For x >= T no failure is possible, hence zero
    continuation value suffices. Upper and lower sums are checked so signed
    64-bit operations cannot overflow. The largest dot product is at most
    Q * 2Q, and multiplier times any pmf entry is at most 100M * Q.
    """
    if not (0 <= price <= 2 * Q and 0 <= multiplier <= 100 * M):
        raise ValueError("Price or multiplier outside verifier bounds")
    values, worst = {}, -price
    for n in sorted(rows, reverse=True):
        null, _, _, fail_up, all_lo = rows[n]
        stop = ((total - n) * fail_up + total - 1) // total - multiplier * null // M
        pay = price * all_lo // Q
        v = np.maximum(stop, 0)
        for m, later in values.items():
            future = (bridge(n, m, len(v)) @ later + Q - 1) // Q
            np.maximum(v, future - pay, out=v)
        mass = sum(map(int, v))
        if mass > 2 * Q:
            raise ArithmeticError("Bound too large for subsequent matrix products")
        values[n] = v
        worst = max(worst, mass - price)
    return worst + (multiplier * CAP + M - 1) // M


def find_multiplier(total, rows, price):
    """Search only. Every candidate must still pass the integer verifier."""
    from scipy.optimize import minimize_scalar

    matrices = {(i, j): bridge(i, j, len(rows[i][0])) / Q
                for i in rows for j in rows if i < j}

    def objective(lam):
        values = {}
        for n in sorted(rows, reverse=True):
            null, _, _, fail_up, all_lo = rows[n]
            v = np.maximum((1 - n / total) * fail_up - lam * null, 0)
            for m, later in values.items():
                np.maximum(v, matrices[n, m] @ later - (price / Q) * all_lo, out=v)
            values[n] = v
        return max(v.sum() for v in values.values()) - price + lam * CAP

    best = minimize_scalar(objective, bounds=(0, 100), method="bounded",
                           options={"xatol": 1e-9})
    return int(round(M * best.x))


def workloads():
    for study, arm in ARMS.items():
        path = ROOT / study / "results" / "attempts.jsonl"
        runs = [json.loads(line) for line in path.read_text().splitlines()]
        models = ("plain", "residual") if study == "readcost" else (
            "residual" if study == "replicate" else "plain",)
        for model in models:
            for task, T in BARS.items():
                key = "/".join((study, model, task))
                chosen = [r for r in runs if r["arm"] == arm and r["task"] == task
                          and r.get("model", "plain") == model]
                if not chosen or len(chosen) != len({r["seed"] for r in chosen}):
                    raise ValueError("Missing or duplicate starts in " + key)
                checks = [c for r in chosen for c in r["checks"]]
                if not all(c["images"] == N and type(c["count"]) is int for c in checks):
                    raise ValueError("Not a full panel in " + key)
                yield key, T, sorted(c["count"] for c in checks)


def evaluate(T, counts, multiplier=None):
    rows = mixtures(N, T, counts, LENGTHS)
    floor, n, cutoff, num, den = baseline(N, rows)
    if floor <= 0:
        raise ValueError("No positive single-look floor")
    price = 1011 * floor // 1000
    if multiplier is None:
        multiplier = find_multiplier(N, rows, price)
    if type(multiplier) is not int:
        raise TypeError("An integer multiplier is required")
    slack = -upper_net(N, rows, price, multiplier)
    if slack <= 0:
        raise ArithmeticError("Multiplier does not certify the bound")
    return dict(checks=len(counts), sha256=sha256(json.dumps(counts).encode()).hexdigest(),
                floor=floor, length=n, cutoff=cutoff, numerator=num, denominator=den,
                price=price, multiplier=multiplier, slack=slack)


def main(args):
    if args not in ([], ["--find"]):
        raise SystemExit("usage: certify.py [--find]")
    expected = None if args else json.loads(WITNESS.read_text())
    results = {}
    for name, T, counts in workloads():
        lam = None if args else expected[name]["multiplier"]
        row = evaluate(T, counts, lam)
        results[name] = row
        if not args:
            print(name, "net saving at most", -row["slack"], "/", Q)
    if len(results) != 12:
        raise ValueError("Incomplete workload set")
    if args:
        print(json.dumps(results, indent=2))
    elif expected != results:
        raise ValueError("Stored witness does not match the reconstructed bounds")
    else:
        print("Verified all 12 ratios at most 1011/1000.")


if __name__ == "__main__":
    main(sys.argv[1:])
