"""Post hoc, read-only transfer of the one-look credit bound to the cache study."""
from collections import Counter
import json
import math

import numpy as np

import audit
from quality import lower_hull
from search import cutoffs


def tail_table(size, draw, max_errors):
    """Float64 hypergeometric upper tails indexed by (errors, threshold).

    Add one uniformly chosen error to a population with s errors. Crossing y
    requires y-1 errors in the sample and a new one inside it. A threshold
    of draw+1 is impossible. The clamp affects only unreachable boundary states.
    """
    if not (0 <= draw <= size and 0 <= max_errors <= size):
        raise ValueError("Invalid finite population")
    tails = np.zeros((max_errors+1, draw+2), dtype=np.float64)
    tails[:, 0] = 1
    remaining = np.arange(draw, 0, -1, dtype=np.float64)
    for s in range(max_errors):
        prev = tails[s]
        chance = np.minimum(1., remaining/(size-s))
        tails[s+1, 1:-1] = prev[1:-1] + chance*(prev[:-2]-prev[1:-1])
    return tails


def rejection_curves(size, group, draw, allowance, counts, risk):
    """Return the rejection probabilities on feasible group counts for each k.

    This study has k <= group and k <= size-group throughout, so c ranges
    from zero through k inclusive. risk is in units of one per thousand.
    """
    rest = size-group
    if not counts or not 0 <= allowance < min(counts) <= max(counts) <= min(group, rest):
        raise ValueError("Expected failures with the complete 0..k capture support")
    tails = tail_table(rest, draw, max(counts))
    # Use the collector's exact integer cutoffs. c > allowance always rejects.
    threshold = np.zeros(max(counts)+1, dtype=int)
    threshold[:allowance+1] = cutoffs(rest, draw, allowance, risk)[::-1]
    return {k: tails[np.arange(k, -1, -1), threshold[:k+1]] for k in counts}


def pooled_bounds(curves, weights, capture):
    """Minimize expected rejections over placements matching a capture floor.

    This is the float64 version of quality.robust_credit. Check the result
    against the dual evaluated on every original curve at the final slope.
    """
    if set(curves) != set(weights) or not weights or min(weights.values()) <= 0:
        raise ValueError("Missing stratum or nonpositive weight")
    if not 0 <= capture <= sum((len(curves[k])-1)*w for k, w in weights.items()):
        raise ValueError("Infeasible total capture")
    terms, segments = [], []
    for k, curve in curves.items():
        if not np.all((0 <= curve) & (curve <= 1)):
            raise ValueError("Invalid rejection probabilities")
        hull = lower_hull(dict(enumerate(curve.tolist())))
        terms.append(weights[k]*hull[0][1])
        for (x, y), (u, v) in zip(hull, hull[1:]):
            segments.append(((v-y)/(u-x), weights[k]*(u-x)))
    need, multiplier = capture, 0
    for slope, length in sorted(segments):
        if slope >= 0 and need <= 0:
            break
        take = length if slope < 0 else min(need, length)
        terms.append(slope*take)
        need -= take
        multiplier = max(0, slope)
    primal = math.fsum(terms)
    dual = multiplier*capture + math.fsum(
        weights[k]*np.min(curve-multiplier*np.arange(len(curve)))
        for k, curve in curves.items()
    )
    if not math.isclose(primal, dual, rel_tol=0, abs_tol=1e-8):
        raise ArithmeticError("Capture dual and primal disagree")
    return primal


def receipts(task, settings, prices):
    """Replay the three paired arms and recover failures from the full paths."""
    arms = {a: Counter() for a in ("single", "full", "uniform")}
    group = settings["rules"]["single"]["census"]
    allowance = audit.N-settings["target"]
    pairs = Counter()
    rejected = safe_rejected = 0
    for i in range(audit.CAMPAIGNS):
        base = 96000 + 1000*audit.TASKS.index(task) + 10*i
        records = {a: audit.compressed(audit.OUT/f"{i:02d}-{task}-{a}.json.gz") for a in arms}
        full, single = records["full"], records["single"]
        for a, record in records.items():
            stats = audit.campaign_audit(record, full, settings, prices, task, a, base)
            audit.require(stats["verified"] == audit.STARTS and not stats["disagreements"],
                          "Requires complete verified receipts without discrepancies")
            arms[a].update(stats)
        audit.require(single["switched"] and len(single["scores"]) == 2,
                      "Expected two successful anchors and a ranked panel")
        order = audit.ranks([audit.decode(s, False) for s in single["scores"]])
        prefix, = settings["rules"]["single"]["lengths"]
        for ref, row in zip(full["rows"][2:], single["rows"][2:], strict=True):
            audit.require(ref["hit"] == row["hit"], "Single missed a first hit")
            for original, check in zip(ref["checks"], row["checks"]):
                if original["step"] == ref["hit"]:
                    break
                err = audit.bits(original["errors"])
                k, c = int(err.sum()), int(err[order[:group]].sum())
                observed = audit.bits(check["errors"])[:prefix]
                audit.require(k > allowance and c == observed[:group].sum(),
                              "Bad failure alignment or group capture")
                pairs[k, c] += 1
                rejected += int(check["rejected"])
                safe_rejected += int(observed.sum() > allowance)
    return arms, pairs, rejected, safe_rejected


def priced_ms(stats):
    """Replace all billed validation clocks by the frozen tariffs exactly once."""
    return (stats["elapsed_ns"]-stats["validation_ns"]+stats["tariff_ns"])/1e6


def ceiling(arms, rejected, maximum, suffix, campaigns, starts):
    """Fixed accounting with all scheduled first hits retained."""
    total = campaigns*starts
    if not 0 <= rejected <= maximum or suffix <= 0 or total <= 0:
        raise ValueError("Invalid rejection count, suffix price or campaign size")
    bills = {a: priced_ms(stats)/total for a, stats in arms.items()}
    # Restore a suffix to every rejected post-anchor failure, then remove
    # exactly one suffix for each failure in the most optimistic scenario.
    baseline = bills["single"] + rejected*suffix/total
    best = baseline-maximum*suffix/total
    target = 0.97*min(bills["uniform"], bills["full"])
    switch = sum(arms["single"][k] for k in ("extraction_ns", "sorting_ns", "repack_ns"))
    return dict(repriced_ms=bills, restored_ms=baseline, target_ms=target,
                required_rejections=(baseline-target)*total/suffix,
                all_rejected_ms=best, remaining_ms_per_campaign=(best-target)*starts,
                switch_ms_per_campaign=switch/(campaigns*1e6))


def transfer(task, settings):
    single = settings["rules"]["single"]
    prefix, = single["lengths"]
    risk, = single["spends"]
    group = single["census"]
    raw = audit.compressed(audit.DEV/f"{task}.json.gz")["prices"]
    prices = {int(n): float(np.mean(times)) for n, times in raw.items()}
    arms, pairs, rejected, safe_rejected = receipts(task, settings, prices)
    counts = Counter()
    for (k, c), weight in pairs.items():
        counts[k] += weight
    captured = sum(c*w for (k, c), w in pairs.items())
    errors = sum(k*w for k, w in counts.items())
    later = audit.CAMPAIGNS*(audit.STARTS-2)
    suffix = prices[audit.N-prefix]/1e6
    maximum = sum(counts.values())
    result = dict(failures=maximum, errors=errors, capture=captured,
                  fraction=captured/errors, later_starts=later, suffix_ms=suffix)
    result.update(ceiling(arms, rejected, maximum, suffix, audit.CAMPAIGNS, audit.STARTS))
    for name, cap, actual in [("single", risk, rejected), ("no_miss", 0, safe_rejected)]:
        curves = rejection_curves(audit.N, group, prefix-group, audit.N-settings["target"],
                                  counts, cap)
        point = math.fsum(w*curves[k][c] for (k, c), w in pairs.items())
        floor = pooled_bounds(curves, counts, captured)
        audit.require(floor <= point+1e-8, "Infeasible credit floor")
        result[name] = dict(
            rejections=dict(lower=floor, conditional=point, replay=actual),
            credit_ms_per_later_start=dict(lower=floor*suffix/later,
                                           conditional=point*suffix/later,
                                           replay=actual*suffix/later))
    return result


def analyze():
    freeze = audit.read(audit.DEV/"freeze.json")
    audit.verify(audit.DEV, freeze, {t+".json.gz" for t in audit.TASKS})
    names = {f"{i:02d}-{t}-{a}.json.gz" for i in range(audit.CAMPAIGNS)
             for t in audit.TASKS for a in audit.ARMS}
    session = audit.verify(audit.OUT, audit.read(audit.OUT/"complete.json"), names)
    audit.require(session["anchor"] == audit.sha(audit.DEV/"freeze.json"), "Freeze mismatch")
    return {t: transfer(t, freeze["tasks"][t]) for t in audit.TASKS}


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, allow_nan=False))
