"""Post-freeze diagnostic on earlier plain full-check trajectories. No timing inference."""

import itertools
import json
from statistics import mean

import numpy as np
from power import guaranteed, power
from read_live import BASE
from read_replay import encode, replay


def bits(record):
    if record["images"] != 6000:
        raise ValueError("Expected complete checks")
    v = np.unpackbits(np.frombuffer(bytes.fromhex(record["bits"]), dtype=np.uint8))
    if len(v) != 6000 or int(v.sum()) != record["count"]:
        raise ValueError("Unexpected bit total")
    return v


def main():
    folder = BASE / "results"
    summary, md = replay(folder)
    if (
        encode(summary) + "\n" != (folder / "analysis.json").read_text()
        or md != (folder / "REPORT.md").read_text()
    ):
        raise ValueError("Published replay differs")
    rows = [json.loads(line) for line in (folder / "attempts.jsonl").read_text().splitlines()]
    print("# How much can yesterday’s correct images help?\n")
    print(
        "A post-freeze diagnostic on the earlier 24 plain CNN full-check starts per task. For each adjacent pair take every previously correct image as known, reevaluate it in the current recorded vector and average over all new padding and sampling choices. Compare with one uniform 3,584-image screen. The first check has no history and is excluded.\n"
    )
    print(
        "| Panel | Current full result | Checks | Prior correct | Still correct | Uniform reject | History reject | Guaranteed for every order |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for task, t in (("noisy100", 486), ("tiny200", 117)):
        full = [
            row
            for row in rows
            if row["model"] == "plain" and row["arm"] == "full" and row["task"] == task
        ]
        if len(full) != 24:
            raise ValueError("Expected original cohort")
        cells = {"fail": [], "pass": []}
        for row in full:
            panels = [bits(check) for check in row["checks"]]
            for old, now in itertools.pairwise(panels):
                a, k, u = int(old.sum()), int(now.sum()), int((old & now).sum())
                p0, p1 = power(t, k, a, u)
                cert = k < t and guaranteed(6000, t, 3584, t - k, k - u)
                if (cert and abs(p1 - 1) > 1e-9) or (k >= t and max(p0, p1) > 0.010000001):
                    raise ArithmeticError("Impossible risk or power")
                cells["fail" if k < t else "pass"].append((a, u, p0, p1, int(cert)))
        for status, group in cells.items():
            if not group:
                continue
            a, u, p0, p1, cert = zip(*group, strict=True)
            print(
                f"| {task} | {status} | {len(group)} | {mean(a):.1f} | {mean(u):.1f} | {100 * mean(p0):.3f}% | {100 * mean(p1):.3f}% | {sum(cert)} |"
            )
    print(
        "\nHigher rejection is useful on failures and harmful on passes. The counts are means per transition. These are conditional single-step probabilities for previously complete checks. Live histories may be incomplete. Checks within a run are dependent, and the sample favors longer runs. No counterfactual training outcomes or speedups are inferred.\n"
    )
    print(
        "Reproduce with the [plain experiment environment](PROTOCOL.md) and the released [historical inputs](https://github.com/htvarkali/curvature-research/tree/13ea492/readcost/results). Run `python -B plaincheck/archived.py` with both source trees on PYTHONPATH. See the [power derivation](THEORY.md)."
    )


if __name__ == "__main__":
    main()
