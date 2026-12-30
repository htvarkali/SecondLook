"""Build the two additional controls from earlier development counts only."""

import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import flexible
from optimizer import risk
from run_sync import PARAMS


def build(root):
    diagnostic = json.loads((root / "late/diagnostic.json").read_bytes())
    dev = json.loads((root / "readcost/cert.json").read_bytes())
    out = {}
    for task, (_, target, _, a, u, b) in PARAMS.items():
        rule = diagnostic[task]["rule"]
        grid = rule["grid"]
        if grid != list(range(512, 6000, 512)) or target != dev[task]["target"]:
            raise ValueError("Inconsistent grid")
        # Compact the earlier conditional two-look screen into the common decision tables.
        pair = [[0] * min(target, n + 1) for n in [0, *grid]]
        pair[0][0] = 5
        pair[5] = [-1 if x <= a else 8 if x <= u else 0 for x in range(target)]
        pair[8] = [-1 if x <= b else 0 for x in range(target)]
        if risk(6000, target, [2560, 4096], [a, b]) > Fraction(1, 100):
            raise ArithmeticError("Pair budget")
        fixed = {"other_ticks": rule["other_ticks"]}
        coin = Fraction(rule["other_ticks"], 2**32)
        total = 0
        for key, p in [("safe", 1 - coin), ("other", coin)]:
            cuts = rule[key]
            total += p * risk(6000, target, grid, cuts)
            table, actions = flexible.optimize(grid, cuts, [dev[task]["counts"]], target, 250, 6000)
            mask = int(np.argmax(flexible.net(table[:, 0])))
            if mask != 2000:
                raise ValueError("Frozen development mask did not reproduce")
            fixed[key] = flexible.expand(grid, target, mask, actions)
        if not 0 <= coin <= 1 or total > Fraction(1, 100):
            raise ArithmeticError("Mixture budget")
        out[task] = dict(flexible=fixed, pair=dict(other_ticks=0, safe=pair, other=pair))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = build(args.root)
    with args.out.open("x") as f:
        json.dump(data, f, sort_keys=True, separators=(",", ":"))
        f.write("\n")
