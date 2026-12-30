"""Aggregate the paired timing cohort without replaying a trajectory."""
import csv
from io import StringIO
from math import fsum

import numpy as np

from .training import ARMS, TASKS


N = 64
DRAWS = 4000
SEED = 810026
TIMERS = ("observe_ns", "screen_ns", "check_ns", "probe_ns", "paid_ns")
SETUP = ("development_ns", "fit_ns", "compile_ns", "filter_ns")


def _csv(table):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    return stream.getvalue()


def _group(rows):
    groups = {task: {} for task in TASKS}
    for row in rows:
        if row["task"] not in groups or row["arm"] not in ARMS:
            raise ValueError("Unknown task or method")
        block = groups[row["task"]].setdefault(row["seed"], {})
        if row["arm"] in block:
            raise ValueError("Duplicate method for a start")
        if any(type(row[k]) is not int or row[k] < 0 for k in (*TIMERS, "elapsed_ns")):
            raise ValueError("Invalid time")
        if not row["elapsed_ns"] or sum(row[k] for k in TIMERS) > row["elapsed_ns"]:
            raise ValueError("Inconsistent time components")
        if row["forced"] not in (-1, 0, 1) or (row["forced"] and row["bought"]):
            raise ValueError("Invalid bypass")
        secondary = row["secondary"]
        if (secondary is not None) != row["solved"] or (secondary is not None and not 0 <= secondary <= 1):
            raise ValueError("Inconsistent secondary evaluation")
        block[row["arm"]] = row
    for task, blocks in groups.items():
        if len(blocks) != N:
            raise ValueError(f"Expected {N} starts on {task}")
        for block in blocks.values():
            if set(block) != set(ARMS) or sorted(r["order"] for r in block.values()) != list(range(len(ARMS))):
                raise ValueError("Incomplete or misordered paired block")
            if any(block["Certified"][key] != block["Selective"][key]
                   for key in ("limit", "stop", "solved", "secondary")):
                raise ValueError("Certified changed the original decision or outcome")
    return groups


def _summary(task, arm, rows):
    total = sum(r["elapsed_ns"] for r in rows)
    solves = sum(r["solved"] for r in rows)
    secondary = fsum(r["secondary"] for r in rows if r["solved"])
    parts = {key: sum(r[key] for r in rows) for key in TIMERS}
    return dict(task=task, arm=arm, starts=len(rows), solves=solves,
                routed=sum(r["routed"] for r in rows), buys=sum(r["bought"] for r in rows),
                forced_stop=sum(r["forced"] < 0 for r in rows),
                forced_keep=sum(r["forced"] > 0 for r in rows),
                elapsed_ns=total, **parts, ms_per_solve=total/(1e6*solves) if solves else None,
                secondary_mean=secondary/solves if solves else None)


def _contrast(task, other, stats, totals):
    ref = stats[other]["ms_per_solve"]
    cert = stats["Certified"]["ms_per_solve"]
    point = 100*(1-cert/ref) if cert is not None and ref is not None else None
    t, n = totals["Certified"]
    u, m = totals[other]
    undefined = int(np.count_nonzero((n == 0) | (m == 0)))
    lo = hi = None
    if not undefined:
        lo, hi = np.percentile(100*(1-(t/n)/(u/m)), [2.5, 97.5], method="linear")
    return dict(task=task, reference=other, reduction_pct=point, p025=lo, p975=hi,
                resamples=DRAWS, undefined=undefined)


def _number(value):
    return "—" if value is None else f"{value:.3f}"


def _section(task, setup, stats, comparisons):
    lines = [f"## {task.capitalize()}", "",
             "| Policy | Solves | Buys | Forced stop | Forced keep | Total ms | ms/solve | Secondary accuracy |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, r in stats.items():
        lines.append(f"| {arm} | {r['solves']} | {r['buys']} | {r['forced_stop']} | {r['forced_keep']} "
                     f"| {r['elapsed_ns']/1e6:.3f} | {_number(r['ms_per_solve'])} "
                     f"| {_number(r['secondary_mean'])} |")
    lines += ["", "### Certified relative to each alternative", "",
              "| Reference | Reduction (%) | 95% paired percentiles (%) | Undefined resamples |",
              "|---|---:|---:|---:|"]
    for r in comparisons:
        interval = "—" if r["undefined"] else f"{r['p025']:.3f} to {r['p975']:.3f}"
        lines.append(f"| {r['reference']} | {_number(r['reduction_pct'])} | {interval} | {r['undefined']} |")
    c, s = stats["Certified"], stats["Selective"]
    cost = setup["filter_ns"]
    saving = s["elapsed_ns"] - c["elapsed_ns"]
    removable = s["probe_ns"] + s["paid_ns"]
    floor = (s["elapsed_ns"] - removable)/(1e6*s["solves"]) if s["solves"] else None
    lines += ["", f"Selective spent {removable/1e6:.3f} ms on probes and paid predictions. "
              f"Removing all of that time for free would leave {_number(floor)} ms per solve "
              "if every other recorded component stayed fixed. This is an accounting floor for that trace. "
              f"Certified spent {c['check_ns']/1e6:.3f} ms on verification.",
              "", f"Development took {setup['development_ns']/1e6:.3f} ms, fitting {setup['fit_ns']/1e6:.3f} ms, "
              f"shared compilation {setup['compile_ns']/1e6:.3f} ms and additional filter compilation "
              f"{cost/1e6:.3f} ms."]
    if saving > 0:
        count = (cost*N+saving-1)//saving
        lines.append(f"At the observed mean saving of {saving/(N*1e6):.4f} ms per start, "
                     f"the extra compilation would break even after {count} starts.")
    else:
        lines.append("There was no mean saving per start to recover the additional compilation cost.")
    return lines + [""]


def render(rows, setup):
    """Return reproducible text tables from complete, timed, seed-matched records."""
    groups = _group(rows)
    summaries, contrasts = [], []
    report = ["# Does bypassing the probe reduce elapsed training time?", "",
              f"Each task uses {N} paired starts per policy. Total elapsed time includes failures. "
              "Divide that total by all solves to obtain milliseconds per solve. Secondary accuracy "
              "averages only solved attempts. Setup costs are reported separately. Positive reductions "
              "mean Certified took less time per solve. A dash marks an undefined estimate or a suppressed interval.", ""]
    for i, task in enumerate(TASKS):
        if any(type(setup[task][k]) is not int or setup[task][k] < 0 for k in SETUP):
            raise ValueError("Invalid setup time")
        blocks = groups[task]
        indices = np.random.default_rng(SEED+i).integers(0, N, (DRAWS, N))
        stats, totals = {}, {}
        for arm in ARMS:
            ordered = [blocks[seed][arm] for seed in sorted(blocks)]
            stats[arm] = _summary(task, arm, ordered)
            elapsed = np.array([r["elapsed_ns"] for r in ordered], dtype=np.float64)
            solved = np.array([r["solved"] for r in ordered], dtype=np.int64)
            totals[arm] = elapsed[indices].sum(axis=1), solved[indices].sum(axis=1)
        comparisons = [_contrast(task, a, stats, totals) for a in ARMS if a != "Certified"]
        summaries.extend(stats.values())
        contrasts.extend(comparisons)
        report.extend(_section(task, setup[task], stats, comparisons))
    report += ["## Scope", "",
               "The percentage is 100 × (1 − Certified ms per solve / reference ms per solve). "
               f"Each of {DRAWS:,} bootstrap draws resamples entire seed blocks within each task, "
               f"using NumPy default_rng seeds {SEED} for Letter and {SEED+1} for ISOLET. "
               "All policies share the same draw. The interval uses the 2.5th and 97.5th percentiles. "
               "One or more draws with zero solves on either side suppress the entire interval.", "",
               "These are descriptive comparisons conditional on one machine, partition and fitted policy per task. "
               "The intervals do not adjust for multiple comparisons, model fitting, shared system load or drift. "
               "Break-even assumes the observed saving persists and counts only the additional filter compilation "
               "against Selective. It does not establish a deployment speedup.", "",
               "[Time components](summary.csv) · [All contrasts](contrasts.csv)"]
    return {"summary.csv": _csv(summaries), "contrasts.csv": _csv(contrasts),
            "REPORT.md": "\n".join(report)+"\n"}
