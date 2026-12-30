"""Post hoc timing sensitivity. This is a counterfactual and cannot change the trial result."""

import argparse
import json
from pathlib import Path

import numpy as np

import read_stats
from read_replay import replay


def sensitivity(rows, cell):
    """Smallest nonnegative integer ns removed per additional joint read to clear both time gates."""
    if cell["model"] != "plain" or not all(
        cell["gates"][k] for k in ("matched_outcomes", "at_least_12_full_hits", "integrity")
    ):
        return {
            "applicable": False,
            "reason": "Timing alone cannot resolve a fidelity, sample size or audit failure.",
        }
    block = {
        (r["seed"], r["arm"]): r
        for r in rows
        if r["task"] == cell["task"] and r["model"] == "plain"
    }
    seeds = cell["seeds"]
    full = [block[s, "full"] for s in seeds]
    joint = [block[s, "joint"] for s in seeds]
    extra = [sum(len(z["stages"]) - 1 for z in r["checks"]) for r in joint]
    if not sum(extra):
        return {"applicable": False, "reason": "There were no extra reads."}
    # Preserve positive times on every start. No extrapolation beyond this algebraic limit.
    cap = min((r["wall_ns"] - 1) // k for r, k in zip(joint, extra, strict=True) if k)
    n = len(seeds)
    indices = np.random.default_rng(cell["bootstrap_seed"]).integers(n, size=(20000, n))

    def sums(v):
        dtype = object if max(v) * n > np.iinfo(np.int64).max else np.int64
        return np.array(v, dtype=dtype)[indices].sum(axis=1)

    x = sums([r["wall_ns"] for r in joint])
    y = sums([r["wall_ns"] for r in full])
    reads = sums(extra)
    hits = sums([int(r["solved"]) for r in full])
    # Given equal hits per start, a resample must have a hit and strictly smaller joint time.
    # The 250th smallest saving must be positive. Allow at most 249 failed draws.
    required = []
    for d, delta, h in zip(reads, x - y, hits, strict=True):
        if not h or (not d and delta >= 0):
            required.append(cap + 1)
        elif delta < 0:
            required.append(0)
        else:
            required.append(int(delta) // int(d) + 1)
    need_ci = sorted(required, reverse=True)[249]
    j = sum(r["wall_ns"] for r in joint)
    f = sum(r["wall_ns"] for r in full)
    d = sum(extra)
    need_point = max(0, -((19 * f - 20 * j) // (20 * d)))
    need = max(need_ci, need_point)
    if (need == 0) != cell["passed"]:
        raise ArithmeticError("Observed decision disagrees")
    return dict(
        applicable=True,
        reads=d,
        per_start_extra=d / n,
        for_point_ns=need_point if need_point <= cap else None,
        for_interval_ns=need_ci if need_ci <= cap else None,
        for_both_ns=need if need <= cap else None,
    )


def calculate(path):
    data, _ = replay(path)
    rows = [json.loads(s) for s in (path / "attempts.jsonl").read_bytes().splitlines()]
    result = {}
    for cell in data["cells"]:
        if cell["model"] != "plain":
            continue
        task = cell["task"]
        info = sensitivity(rows, cell)
        result[task] = info
        # Independently rerun the original analysis for the threshold and its predecessor.
        threshold = info.get("for_both_ns")
        if threshold is None:
            continue
        for k in {max(0, threshold - 1), threshold}:
            changed = []
            for r in rows:
                if (r["model"], r["task"], r["arm"]) == ("plain", task, "joint"):
                    extra = sum(len(z["stages"]) - 1 for z in r["checks"])
                    r = dict(r, wall_ns=r["wall_ns"] - k * extra)
                changed.append(r)
            observations = read_stats.analyze(changed, data["integrity"])[0]
            check = next(
                c for c in observations["cells"] if c["model"] == "plain" and c["task"] == task
            )
            if check["passed"] != (k >= threshold):
                raise ArithmeticError("Original gate disagrees")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path(__file__).parent / "results")
    args = p.parse_args()
    print(json.dumps(calculate(args.input), indent=2))
