"""Recompute the price-conditional bounds using archived training paths."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from frontier import ceiling
from replay_plain import audit, load_rows, policies

HERE = Path(__file__).resolve().parent


def price(rows, tag, width, grid, blocks):
    values = defaultdict(dict)
    for row in rows:
        if row["width"] != width or row.get("mode", "grid") not in (tag, "direct"):
            continue
        key = (row["n"], row["finish"])
        b = row["block"]
        if b in values[key] or row["ns"] <= 0:
            raise ValueError("Bad or repeated timing")
        values[key][b] = row["ns"]
    keys = {(6000, False)} | {(n, c) for n in grid for c in (False, True)}
    if set(values) != keys or any(set(v) != set(range(blocks)) for v in values.values()):
        raise ValueError("Missing block")

    def total(k):
        return sum(values[k].values())

    return total((6000, False)), {n: (total((n, False)), total((n, True))) for n in grid}


def report(root):
    groups, info = audit(load_rows(root / "plaincheck/results"), policies())
    if not info["passed"]:
        raise ValueError("Missing parity")
    original = json.loads((root / "plaincheck/grid_probe.json").read_text())["rows"]
    new = json.loads((HERE / "defer.json").read_text())["rows"]
    if len(original) != 552 or len(new) != 338:
        raise ValueError("Bad roster")
    print("""# Can a shared budget change the conclusion?

The 36 packed full starts per task supply the exact paths through first hit or horizon. Each row anchors total time W to the same observed wall clock and subtracts L mean full prices to estimate a residual U. The [theorem](THEORY.md) uses these additive prices. B is the residual plus the cheapest expected costs of failed checks. Both must be nonnegative here. The separate and shared columns upper-bound savings in expected time per verified hit. The raw column allows misses to reduce total time, even at a cost in detections. All use 1% per check. None is a live speedup.

| Task | Price model | L | S | W s | U s | B s | Separate | Shared | Raw |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
    details = []
    for name, width, t in (("noisy100", 100, 486), ("tiny200", 200, 117)):
        trials = groups[name]["packed"]
        counts = [z["count"] for row in trials for z in row["checks"]]
        W = sum(r["wall_ns"] for r in trials)
        if len(trials) != 36 or sum(k >= t for k in counts) != sum(r["solved"] for r in trials):
            raise ValueError("Unexpected hits")
        for tag in ("grid", "eager", "deferred"):
            old = tag == "grid"
            num = 12 if old else 13
            ns = range(512, 6000, 512) if old else (1536, 2560, 3584)
            f, pc = price(original if old else new, tag, width, ns, num)
            z = ceiling(6000, t, counts, f, pc, W - Fraction(f * len(counts), num), num)
            print(
                f"| {name} | {tag} | {z['L']} | {z['S']} | {float(z['W'] / 1e9):.3f} | {float(z['U'] / 1e9):.3f} | {float(z['B'] / 1e9):.3f} | {float(z['separate']):.4f}% | {float(z['shared']):.4f}% | {float(z['raw']):.4f}% |"
            )
            if not old:
                for n, (r, c) in pc.items():
                    details.append(
                        f"| {width} | {tag} | {n} | {f / num / 1e6:.3f} | {r / num / 1e6:.3f} | {c / num / 1e6:.3f} |"
                    )
    print("""
## Is delaying the gather cheaper?

The old grid uses 11 prefix lengths with free ordering and 12 timing blocks. The new test uses three lengths and includes making a new permutation. Eager gathers the entire panel up front. Deferred gathers the rest only if needed. Both include scoring, reading, counting and packing. The direct full control does no shuffling. Each of the 13 timed blocks per head rotates a shuffled order of the 13 paths. Each path visits each slot once. We checked all correctness bits against the original order after applying the permutation. Labels and inputs are synthetic and paths are forced. Timing differences can reflect hardware noise. Only compare eager with deferred within this test. The two price grids have different full prices and available actions.

| Outputs | Gather | Prefix | Full ms | Reject ms | Complete ms |
|---:|---|---:|---:|---:|---:|""")
    print(*details, sep="\n")
    print("""
In addition to the direct option, a blind 1% skip with a free skip path can save at most 1% of the entire full validation bill before charging any recovery. This diagnostic changes the menu by allowing zero reads. It cannot alone meet a 5% end-to-end target when U is nonnegative. A fair live comparison still needs sparse full checks and independently trained starts.""")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=HERE.parent)
    report(p.parse_args().root)
