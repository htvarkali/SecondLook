"""Exact free-read oracle for the same historical ranking in fixed order."""
from fractions import Fraction as F
import json
from pathlib import Path

import numpy as np

from analyze import DEV, N, OUT, bits, rank_ids, read, require


def prices(witnesses, size, alpha):
    """One-based first decisive error, or size+1 for a pass."""
    require(witnesses and all(1 <= t <= size+1 for t in witnesses), "Bad witness")
    failures = sorted(t for t in witnesses if t <= size)
    den = size*len(witnesses)
    zero_risk = F(sum(size-t for t in failures), den)
    free = (1-alpha)*zero_risk+alpha*F((size-1)*len(failures),den)
    # Under the cap, reject all certified failures and spend alpha otherwise.
    best = (F(0),-1)
    hits = 0
    for n in range(1,size):
        while hits < len(failures) and failures[hits] <= n:
            hits += 1
        best = max(best, ((size-n)*(hits+alpha*(len(failures)-hits))/den, -n))
    return zero_risk,free,best[0],-best[1]


def witnesses_for(rows, order, target):
    result = []
    for row in rows:
        for q in row["checks"]:
            errors = bits(q["errors"])[order]
            locations = np.flatnonzero(errors)
            allowed = len(order)-target
            if len(locations) <= allowed:
                result.append(len(order)+1)
                break
            result.append(int(locations[allowed])+1)
    return result


def main():
    plans = read(DEV/"freeze.json")["tasks"]
    records = [json.loads(s) for s in (OUT/"attempts.jsonl").read_text().splitlines()]
    report = read(Path(__file__).with_name("frontier.json"))
    out = {}
    for task, plan in plans.items():
        order = rank_ids(read(OUT/f"{task}-rank.json"))
        rows = [r for r in records if r["arm"]=="full" and r["task"]==task]
        require(len(rows)==20, "Missing run")
        w = witnesses_for(rows,order,plan["target"])
        zero,free,single,n = prices(w,N,F(1,100))
        cert = report["tasks"][task]
        require(cert["checks"]==len(w) and cert["failures"]==sum(t<=N for t in w),
                "Mismatched populations")
        ranked = F(cert["priority_single"][0],report["scale"])
        out[task] = dict(
            witnesses=w, pass_code=N+1, free_zero_risk=str(zero), free_cap=str(free),
            best_single=str(single), best_single_length=n, ranked_lower=str(ranked),
            clears_free_oracle=ranked>free, ratio_lower=str(ranked/free) if free else None)
    print(json.dumps(out,indent=2,sort_keys=True))


if __name__ == "__main__":
    main()
