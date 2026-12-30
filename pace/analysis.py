"""Paired, failure-inclusive elapsed time per detected hit on fixed training paths."""
import csv
from decimal import Decimal
from io import StringIO
from math import fsum, isfinite

import numpy as np

from .policy import ARMS
from .training import TASKS

PAIRS = (tuple((a, "Dense") for a in ARMS if a != "Dense")
         + tuple((a, b) for a in ("Repaired", "Adaptive") for b in ("Original", "Tail", "BestMask"))
         + (("Adaptive", "Repaired"), ("Robust", "BestMask"), ("Robust", "Tail"), ("Robust", "Repaired")))
N, DRAWS, SEED = 192, 10_000, 812370


def _csv(table):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    return stream.getvalue()


def _verify(row, rate):
    arm, hit, steps = row["arm"], row["hit"], row["steps"]
    if row["lr"] != (.003 if arm == "Original" else rate):
        raise ValueError("Wrong learning rate")
    total, parts = row["elapsed_ns"], row["validation_ns"]
    if (type(total) is not int or type(parts) is not int or not 0 < parts <= total
            or total > np.iinfo(np.int64).max // (N*N)):
        raise ValueError("Inconsistent or overflowing clocks")
    quality = row["holdout"]
    if ((quality is None) != (hit is None)
            or (quality is not None and not 0 <= quality <= 1)):
        raise ValueError("Inconsistent secondary panel")
    checks = row["checks"]
    times = [t for t, _ in checks]
    target = row["target"]
    if (not 0 < target <= 520 or not times or times[0] != 0 or times[-1] != steps
            or steps != (80 if hit is None else hit) or times != sorted(set(times))
            or any(t not in range(0, 81, 5) or not 0 <= c <= 520 for t, c in checks)
            or next((t for t, c in checks if c >= target), None) != hit
            or (arm in ("Original", "Dense") and times != list(range(0, steps+1, 5)))
            or (arm == "End" and times not in ([0], [0, 80]))):
        raise ValueError("Invalid monitored path")


def _group(rows, settings):
    groups = {task: [{} for _ in range(N)] for task in TASKS}
    for task in TASKS:
        cfg = settings[task]
        if (not isfinite(cfg["rate"]) or cfg["rate"] <= 0 or any(
                type(cfg[k]) is not int or cfg[k] < 0 for k in ("development_ns", "pilot_ns"))):
            raise ValueError("Invalid setup")
    for row in rows:
        task, arm, i = row["task"], row["arm"], row["index"]
        if task not in groups or arm not in ARMS or type(i) is not int or not 0 <= i < N:
            raise ValueError("Unknown task, arm or index")
        block = groups[task][i]
        if arm in block:
            raise ValueError("Duplicate paired observation")
        _verify(row, settings[task]["rate"])
        block[arm] = row
    for blocks in groups.values():
        seeds, targets = set(), set()
        for block in blocks:
            if (set(block) != set(ARMS) or len({r["seed"] for r in block.values()}) != 1
                    or {r["position"] for r in block.values()} != set(range(len(ARMS)))):
                raise ValueError("Incomplete or unpaired block")
            seeds.add(block["Dense"]["seed"])
            targets.update(r["target"] for r in block.values())
            # At the same rate, passive observations must agree even after Dense stops.
            observed, accepted = {}, {}
            for r in block.values():
                for t, count in r["checks"]:
                    if observed.setdefault((r["lr"], t), count) != count:
                        raise ValueError("Mismatched progress on a shared trajectory")
                if r["hit"] is not None:
                    if accepted.setdefault((r["lr"], r["hit"]), r["holdout"]) != r["holdout"]:
                        raise ValueError("Same hit with different secondary accuracy")
        if len(seeds) != N or len(targets) != 1:
            raise ValueError("Repeated seed or changing target")
    return groups


def _summary(task, arm, rows):
    elapsed = sum(r["elapsed_ns"] for r in rows)
    val = sum(r["validation_ns"] for r in rows)
    held = [r["holdout"] for r in rows if r["hit"] is not None]
    solves = len(held)
    return dict(task=task, arm=arm, lr=rows[0]["lr"], starts=len(rows), solves=solves,
                updates=sum(r["steps"] for r in rows), checks=sum(len(r["checks"]) for r in rows),
                elapsed_ns=elapsed, validation_ns=val, other_ns=elapsed-val,
                ms_per_solve=elapsed/(1e6*solves) if solves else None,
                validation_ms_per_solve=val/(1e6*solves) if solves else None,
                holdout_on_solves=fsum(held)/solves if solves else None)


def _interval(left, right):
    """Nonparametric paired percentiles. Outward order statistics, no deleted draws."""
    cost_a, hits_a = left
    cost_b, hits_b = right
    undefined = int(np.count_nonzero((hits_a == 0) | (hits_b == 0)))
    if undefined:
        return None, None, undefined
    denominator = cost_b * hits_a
    reductions = 100.0 * (denominator - cost_a*hits_b) / denominator
    tail = (len(reductions)-1)//80  # floor(0.0125 * (B - 1))
    ordered = np.sort(reductions)
    return float(ordered[tail]), float(ordered[-1-tail]), 0


def _contrast(task, arm, ref, blocks, stats, totals, setup):
    a, b = stats[arm], stats[ref]
    sa, sb = a["solves"], b["solves"]
    common = [(block[arm], block[ref]) for block in blocks
              if block[arm]["hit"] is not None and block[ref]["hit"] is not None]
    later = sum(x["hit"] > y["hit"] for x, y in common)
    earlier = sum(x["hit"] < y["hit"] for x, y in common)
    disagreements = sb - len(common) + later + earlier
    quality_sum = sum(Decimal(str(x["holdout"])) - Decimal(str(y["holdout"])) for x, y in common)
    low, high, undefined = _interval(totals[arm], totals[ref])
    # Difference in ns per solve = gain / (sa * sb), exact before division.
    gain = b["elapsed_ns"]*sa - a["elapsed_ns"]*sb
    valid = bool(sa and sb)
    reduction = 100*gain/(b["elapsed_ns"]*sa) if valid else None
    primary = (arm, ref) == ("Repaired", "Dense")
    passed = (valid and low is not None and low > 0 and 20*gain >= b["elapsed_ns"]*sa
              and 20*disagreements <= sb and bool(common) and 200*quality_sum >= -len(common))
    amortize = None
    if primary and valid and gain > 0:
        amortize = (setup["development_ns"]*sa*sb + gain-1)//gain
    return dict(task=task, arm=arm, reference=ref, reduction_pct=reduction,
                lower_pct=low, upper_pct=high, undefined=undefined,
                common=len(common), missed=sb-len(common), gained=sa-len(common),
                delayed=later, earlier=earlier, disagreement_count=disagreements,
                disagreement_pct=100*disagreements/sb if sb else None,
                holdout_diff_common=float(quality_sum/len(common)) if common else None,
                validation_saved_ns=b["validation_ns"]-a["validation_ns"],
                other_added_ns=a["other_ns"]-b["other_ns"],
                net_loss_charge_ns=b["elapsed_ns"]*(sb-sa)/sb if sb else None,
                gain_numerator=gain, saving_ns_per_solve=gain/(sa*sb) if valid else None,
                amortize_solves=amortize, primary_pass=passed if primary else None)


def _fmt(value, places=3):
    return "—" if value is None else f"{value:.{places}f}"


def _section(task, stats, contrasts, setup):
    primary = next(c for c in contrasts if c["primary_pass"] is not None)
    rows = [f"## {'Letter' if task == 'letter' else 'ISOLET'}", "",
            f"**Repaired versus Dense {'passes' if primary['primary_pass'] else 'fails'}.** "
            f"The tuned AdamW learning rate was {setup['rate']}.", "",
            "| Policy | Solves | Checks | Total ms | Validation ms | ms/solve | Secondary accuracy on solves |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for s in stats.values():
        rows.append(f"| {s['arm']} | {s['solves']} | {s['checks']} | {s['elapsed_ns']/1e6:.3f} | "
                    f"{s['validation_ns']/1e6:.3f} | {_fmt(s['ms_per_solve'])} | "
                    f"{_fmt(s['holdout_on_solves'], 5)} |")
    rows += ["", "| Policy vs reference | Reduction % | 97.5% interval | Missed | Delayed | Earlier | Gained | Common | Secondary Δ |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in contrasts:
        interval = "—" if c["undefined"] else f"{c['lower_pct']:.3f} to {c['upper_pct']:.3f}"
        rows.append(f"| {c['arm']} vs {c['reference']} | {_fmt(c['reduction_pct'])} | {interval} | "
                    f"{c['missed']} | {c['delayed']} | {c['earlier']} | {c['gained']} | "
                    f"{c['common']} | {_fmt(c['holdout_diff_common'], 6)} |")
    k = primary["amortize_solves"]
    charge = primary["net_loss_charge_ns"]
    rows += ["", f"Repaired disagreed with Dense on {_fmt(primary['disagreement_pct'])}% of Dense hits. "
             f"Across all starts it saved {primary['validation_saved_ns']/1e6:.3f} ms on checks. "
             f"Other time changed by {primary['other_added_ns']/1e6:+.3f} ms. "
             f"The missed-hit charge was {_fmt(None if charge is None else charge/1e6)} ms.", "",
             f"Rate selection took {setup['pilot_ns']/1e9:.3f} s, shared with Dense. "
             f"Additional development took {setup['development_ns']/1e9:.3f} s. "
             + (f"At the observed rates this would break even after {k} solves."
                if k is not None else "There is no defined positive saving to amortize development."), ""]
    return rows


def render(rows, lock):
    """Generate stable output regardless of input order. No experiments or data access."""
    settings = lock["tasks"]
    groups = _group(rows, settings)
    summaries, contrasts, sections = [], [], []
    for i, task in enumerate(TASKS):
        blocks = groups[task]
        indices = np.random.default_rng(SEED+i).integers(0, N, (DRAWS, N))
        stats, totals = {}, {}
        for arm in ARMS:
            ordered = [block[arm] for block in blocks]
            stats[arm] = _summary(task, arm, ordered)
            costs = np.array([r["elapsed_ns"] for r in ordered], dtype=np.int64)
            hits = np.array([r["hit"] is not None for r in ordered], dtype=np.int64)
            totals[arm] = costs[indices].sum(axis=1), hits[indices].sum(axis=1)
        pairs = [_contrast(task, a, b, blocks, stats, totals, settings[task]) for a, b in PAIRS]
        summaries.extend(stats.values())
        contrasts.extend(pairs)
        sections.extend(_section(task, stats, pairs, settings[task]))
    passed = all(c["primary_pass"] for c in contrasts if c["primary_pass"] is not None)
    report = ["# Can fewer validation checks reduce elapsed time per success?", "",
              f"**Primary criterion {'met' if passed else 'not met'} across both tasks.** "
              "Repaired must save at least 5% versus Dense with a strictly positive lower interval endpoint "
              "on each task. It may disagree on at most 5% of Dense hits and lose at most 0.005 mean "
              "secondary accuracy on common successes. An undefined quantity fails. Other comparisons are descriptive.", "",
              f"Each policy has {N} paired starts per task. Total time includes failures. "
              "Reduction is 100 × (1 − policy time per solve / reference time per solve). "
              "Missed and gained count successes unique to reference and policy respectively. "
              "Delayed and earlier count changed detection steps on common successes. "
              "Secondary Δ averages policy minus reference accuracy on that common subset only. "
              "Original uses learning rate 0.003 and may follow different paths.", "",
              *sections, "## Interpretation", "",
              "For Repaired to beat Dense, validation time saved must exceed the sum of added nonvalidation "
              "time and the number of missed successes times Dense time per solve. This identity requires "
              "positive solve counts. The CSV records the exact saving numerator, equal to this surplus "
              "multiplied by Dense solves. Break-even divides additional development by positive time saved "
              "per solve and rounds up. It assumes stationary costs and success rates.", "",
              f"Each of {DRAWS:,} bootstrap replicates resamples whole seed blocks within a task, "
              f"sharing the same indices across arms. NumPy default_rng seeds are {SEED} and {SEED+1} in task order. "
              "The 1.25th and 98.75th percentiles round outward to observed order statistics. Any zero-solve "
              "replicate suppresses that interval. Dashes indicate undefined or suppressed results. "
              "These intervals condition on fitted schedules, fixed panels and this timing environment. "
              "They do not adjust for time drift or refitting. The empirical quality and disagreement "
              "checks give no population guarantees.", "",
              "[Time components](summary.csv) · [All contrasts and undefined counts](contrasts.csv)"]
    return {"summary.csv": _csv(summaries), "contrasts.csv": _csv(contrasts),
            "REPORT.md": "\n".join(report)+"\n"}
