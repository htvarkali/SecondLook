"""Exact one-checkpoint cost brackets for random failures and priced batches."""
import argparse
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from math import comb
from operator import index
from pathlib import Path
from typing import NamedTuple


class Bounds(NamedTuple):
    adaptive_lower: Fraction
    fixed_lower: Fraction
    upper: Fraction
    completion: Fraction


def costs(k, d, q, tariff):
    """Return exact bounds for a regular grid, with tariff keyed by chunk size.

    k is the number of current errors required for rejection, d the maximum
    turnover on failure, and q the probability of a failing checkpoint.
    """
    k, d, q = index(k), index(d), Fraction(q)
    prices = {index(size): Fraction(price) for size, price in tariff.items()}
    lengths = sorted(prices)
    if not lengths or lengths[0] <= 0 or any(
        size != j * lengths[0] or prices[size] < 0
        for j, size in enumerate(lengths, 1)
    ):
        raise ValueError("Expected a complete regular grid of nonnegative prices")
    n, m = lengths[-1], lengths[-1] - k
    if not 1 <= k <= n or not 0 <= d <= min(k, m) or not 0 <= q <= 1:
        raise ValueError("Invalid certificate size, turnover cap or failure probability")
    grid = [0, *lengths]

    # Independent uniform placements of k-d old and d outside errors.
    old = k - d
    last = ([(x, comb(x-1, old-1)) for x in range(old, k+1)] if old else [(0, 1)])
    placements = comb(k, old) * comb(m, d)

    def outside(limit):
        return comb(min(limit, m), d) if limit >= 0 else 0

    lower, upper = {}, {}
    for u in grid[:-1]:
        count = sum(weight * outside(u-x) for x, weight in last)
        lower[u] = 1 - q * Fraction(count, placements)
        upper[u] = 1 - q * Fraction(outside(u-k), comb(m, d))

    def paths(reach):
        best = {0: Fraction(0)}
        for v in lengths:
            best[v] = min(best[u] + reach[u] * prices[v-u] for u in best)
        return best

    full = paths(dict.fromkeys(grid, 1))
    # Finishing at a larger grid point may be cheaper than hitting a given one.
    envelope = {n: full[n]}
    for u, v in reversed(list(zip(grid, lengths))):
        envelope[u] = min(full[u], envelope[v])
    adaptive = sum((envelope[v] - envelope[u]) * lower[u] for u, v in zip(grid, lengths))
    return Bounds(adaptive, paths(lower)[n], paths(upper)[n], full[n])


def illustration(folder):
    """Read only development data. No held-out clocks or trajectories enter."""
    freeze = json.loads((folder / "freeze.json").read_bytes())
    for task in ("average", "segments"):
        name = task + ".json.gz"
        raw = (folder / name).read_bytes()
        if sha256(raw).hexdigest() != freeze["files"][name]:
            raise ValueError("Development receipt hash mismatch")
        gather = json.loads(gzip.decompress(raw))["prices"]["gather"]
        if set(map(int, gather)) != set(range(1024, 12289, 1024)) or any(
            len(sample) != 8 for sample in gather.values()
        ):
            raise ValueError("Unexpected calibration design")
        tariff = {int(size): Fraction(sum(sample), len(sample)) for size, sample in gather.items()}
        k = max(tariff) - freeze["tasks"][task]["target"] + 1
        for d in (16, 128):
            yield task, k, d, costs(k, d, Fraction(1, 2), tariff)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, default=Path(__file__).with_name("development"))
    parser.add_argument("--exact", action="store_true", help="Print full rational cost ratios")
    args = parser.parse_args()
    print("task K d completion_ns adaptive_lower_ratio fixed_lower_ratio upper_ratio")
    for task, k, d, result in illustration(args.development):
        ratios = [x / result.completion for x in result[:3]]
        values = ratios if args.exact else [f"{float(r):.16f}" for r in ratios]
        print(task, k, d, result.completion, *values)
