"""Render a wave from its five flat evidence tables, with no model or device imports."""
import csv
from itertools import product
from math import isclose, isfinite
from pathlib import Path

# Protocol v1. Require complete evidence before interpreting the 32 contrasts.
CELLS = tuple("_".join(parts) for parts in product(
    ("digits", "fashion"), ("resmlp", "conv"), ("sgd", "adamw")))
METHODS = ("Fixed", "Progress", "MissCheap", "MissRich", "TimeCheap", "TimeControl", "TimeRich")
REFERENCES = ("Fixed", "TimeCheap", "TimeControl", "MissRich")
SIZES = {"test": 256, "shift": 64}
SEEDS = (0, 1, 2)
NA = "—"


def _label(cell):
    data, arch, opt = cell.split("_")
    return " ".join((data.title(), "MLP" if arch == "resmlp" else "CNN",
                     "SGD" if opt == "sgd" else "AdamW"))


def _read(path, keys, expected):
    rows = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for raw in csv.DictReader(stream):
            row = {}
            for name, value in raw.items():
                if name in ("cell", "method", "reference", "split"):
                    row[name] = value
                elif value == "":
                    row[name] = None
                else:
                    number = float(value)
                    if not isfinite(number):
                        raise ValueError(f"{path.name}: nonfinite {name}")
                    row[name] = number
            key = tuple(row[k] for k in keys)
            if key in rows:
                raise ValueError(f"{path.name}: duplicate {key}")
            rows[key] = row
    mismatch = set(rows) ^ set(expected)
    if mismatch:
        raise ValueError(f"{path.name}: missing or unexpected records {sorted(mismatch, key=str)[:3]}")
    return rows


def _table(headers, rows):
    lines = [" | ".join(headers), " | ".join(["---"] + ["---:"] * (len(headers)-1))]
    for row in rows:
        if len(row) != len(headers):
            raise ValueError("Wrong table width")
        lines.append(" | ".join(map(str, row)))
    return "\n".join(f"| {line} |" for line in lines)


def _number(x, places=2):
    if x is None:
        return NA
    if x and abs(x) < .5 * 10**-places:  # Never display a nonzero endpoint as zero.
        return f"{x:.2g}"
    return f"{x:.{places}f}"


def _percent(x):
    if x is None:
        return NA
    if .9995 <= x < 1:
        return ">99.9%"
    return f"{_number(100*x, 1)}%"


def _delta(a, b):
    return None if a is None or not b else 100 * (a / b - 1)


def _same(a, b):
    return a is b if a is None or b is None else isclose(a, b, abs_tol=1e-8)


def _contrast(row, a, b, draws):
    change, low, high = (row[k] for k in ("pct", "low", "high"))
    valid = row["valid_boot"]
    if (row["method"] != "TimeRich" or row["forest_seed"] != 0 or
            not _same(change, _delta(a, b)) or row["n_boot"] != draws or
            not 0 <= valid <= draws):
        raise ValueError(f"Inconsistent comparison in {row['cell']} vs {row['reference']}")
    interval = bool(draws and valid == draws and change is not None)
    if (low is not None) != interval or (high is not None) != interval or (interval and low > high):
        raise ValueError(f"Inconsistent interval in {row['cell']} vs {row['reference']}")
    if change is None or not draws:
        return _number(change)
    return f"{_number(change)} [{_number(low)}, {_number(high)}]" if interval else f"{_number(change)} [—]"


def _primary(summary, contrasts):
    rows, qualified = [], []
    for cell in CELLS:
        comparisons = [contrasts[cell, "test", ref] for ref in REFERENCES]
        cost = summary[cell, "test", 0, "TimeRich"]["cost"]
        changes = [_contrast(r, cost, summary[cell, "test", 0, r["reference"]]["cost"], 20_000)
                   for r in comparisons]
        incremental = all(r["high"] is not None and r["high"] < 0 for r in comparisons)
        cheap = contrasts[cell, "test", "TimeCheap"]["pct"]
        qualifies = incremental and cheap <= -15
        if any(r["incremental_cell"] != incremental or r["qualifying_cell"] != qualifies
               for r in comparisons):
            raise ValueError(f"Inconsistent qualification flags for {cell}")
        if qualifies:
            qualified.append(cell)
        rows.append([_label(cell), *changes, "Yes" if qualifies else "No"])

    broad = len(qualified) >= 6 and all(len(set(axis)) == 2 for axis in zip(
        *(c.split("_") for c in qualified)))
    primary = [r for r in contrasts.values() if r["split"] == "test"]
    withheld = sum(r["high"] is None for r in primary)
    better = sum(r["high"] is not None and r["high"] < 0 for r in primary)
    worse = sum(r["low"] is not None and r["low"] > 0 for r in primary)
    uncertain = len(primary) - withheld - better - worse
    return [
        "# Restarting image classifiers",
        f"**{len(qualified)} of 8 settings qualified.** The prespecified criterion for a broad "
        f"reduction in update cost was {'met' if broad else 'not met'}. "
        "Device timing is a separate descriptive check.",
        f"Across 32 comparisons, **{better}** intervals favored TimeRich, **{worse}** favored "
        f"the comparator and **{uncertain}** included zero. Unavailable intervals totaled **{withheld}**.",
        "## Does the curvature probe reduce work per hit?",
        "Each entry is the percentage change for TimeRich relative to the column method, "
        "with a paired interval in brackets. **Negative favors TimeRich.** Work per hit divides "
        "total charged updates, including discarded attempts, by the number of hits. "
        "A dash means the quantity is undefined or the interval was withheld.",
        _table(["Setting", *REFERENCES, "Qualifies"], rows),
        "All four upper bounds must be below zero and the estimated saving versus TimeCheap "
        "must reach 15%. Decisions use unrounded values. A broad claim requires six or more "
        "qualifying settings spanning both datasets, architectures and optimizers. "
        "An inconclusive interval does not establish equivalence.",
        "The [primary comparisons](contrasts.csv) use 256 paired CPU starts per setting, forest "
        "seed 0 and 20,000 paired bootstrap draws. The 99.84375% percentile intervals target "
        "approximately 95% simultaneous coverage across 32 comparisons by Bonferroni adjustment. "
        "They condition on fitted policies, panels and targets. Any undefined draw withholds "
        "that interval. The shift, alternate forest seeds and device trials are descriptive.",
    ]


def _outcomes(summary, contrasts):
    costs, harms, shift = [], [], []
    for cell in CELLS:
        label = _label(cell)
        ordinary = {m: summary[cell, "test", 0, m] for m in METHODS}
        changed = {m: summary[cell, "shift", 0, m] for m in METHODS}
        costs.append([label, *(_number(r["cost"]) for r in ordinary.values())])
        rich, fixed = ordinary["TimeRich"], ordinary["Fixed"]
        harms.append([label, int(rich["solves"]), int(rich["warnings"]), int(rich["foregone"]),
                      _percent(rich["p_solve_160"]), _percent(fixed["p_solve_160"]),
                      _percent(rich["secondary"]), _percent(fixed["secondary"])])
        rich = changed["TimeRich"]
        for ref in REFERENCES:
            _contrast(contrasts[cell, "shift", ref], rich["cost"], changed[ref]["cost"], 0)
        shift.append([label, int(changed["Fixed"]["solves"]), int(rich["solves"]),
                      int(rich["foregone"]), _number(contrasts[cell, "shift", "Fixed"]["pct"]),
                      _zero_methods(changed)])
    return [
        "## Update equivalents per hit",
        "Fixed tunes a timeout. Progress thresholds accuracy. Miss rules predict a miss by "
        "update 80. Time rules weigh hit probability against capped remaining work at each cutoff. "
        "Rich adds two directional curvature probes. TimeControl instead measures gradient "
        "variability across other minibatches. Both pay four extra update equivalents on "
        "survivors at update 10. The proxy assigns no cost to cheap features or prediction.",
        _table(["Setting", *METHODS], costs),
        "Digits and Fashion-MNIST each use a residual MLP and a CNN with momentum SGD or AdamW. "
        "A hit is the first monitored accuracy reaching the setting's target on 320 images, "
        "checked every five updates from 0 to 80. Compare methods within a row only.",
        "## What the warnings discard",
        "Counts refer to TimeRich on the 256 ordinary starts. Foregone counts warnings on runs "
        "that would have hit by update 80. P160 estimates at least one hit within 160 charged "
        "updates under independent resampling of attempts. Accuracy averages only accepted hits "
        "on 40 withheld Digits or 1,680 withheld Fashion images. It reflects selection on a "
        "reused internal panel and cannot establish population accuracy.",
        _table(["Setting", "Hits", "Warnings", "Foregone", "P160 rich", "P160 fixed",
                "Accuracy rich", "Accuracy fixed"], harms),
        "## Half-scale initialization",
        "Each setting uses 64 fresh starts with initial parameters halved and policies unchanged. "
        "Foregone again refers to TimeRich. A zero count leaves cost per hit undefined. "
        "After zero hits the exact one-sided 95% upper limit on hit probability is "
        f"{100*(1-.05**(1/64)):.2f}% on shift and {100*(1-.05**(1/256)):.2f}% on ordinary starts. "
        "The [per-policy table](summary.csv) includes all counts, cutoffs, spend and success rates.",
        _table(["Setting", "Fixed hits", "TimeRich hits", "Foregone", "Change vs Fixed (%)",
                "Methods with zero hits"], shift),
    ]


def _zero_methods(rows):
    return ", ".join(method for method, r in rows.items() if not r["solves"]) or "None"


def _sensitivity(summary):
    rows = []
    for cell in CELLS:
        def comparison(ref, split="test"):
            return " / ".join(_number(_delta(summary[cell, split, seed, "TimeRich"]["cost"],
                                             summary[cell, split, seed, ref]["cost"]), 1)
                              for seed in SEEDS)
        rows.append([_label(cell), *(comparison(ref) for ref in REFERENCES),
                     comparison("Fixed", "shift")])
    return [
        "## Sensitivity to fitting the forest",
        "Entries are changes in TimeRich cost per hit (%) for forest seeds **0 / 1 / 2** on "
        "the same evaluation starts. The last column alone uses the shifted starts. "
        "These refits assess sensitivity to fitting randomness and add no independent trials.",
        _table(["Setting", *REFERENCES, "Shift vs Fixed"], rows),
    ]


def _fallback(rows):
    table = []
    for cell in CELLS:
        fields = []
        for split, n in SIZES.items():
            row = rows[cell, split]
            ratio = row["mix_vs_timeout_ratio"]
            if (row["n"] != n or row["forest_seed"] != 0 or row["method"] != "TimeRich" or
                    row["reference"] != "Fixed" or row["mc_attempts"] != 100_000 or
                    row["bound_applicable"] != (ratio is not None) or
                    (ratio is not None and ratio > 1.25 + 1e-12)):
                raise ValueError(f"Inconsistent fallback in {cell} {split}")
            mc = _number(row["mc_ratio"], 3)
            simulation = NA if mc == NA else f"{mc} ({_number(row['mc_ratio_se'], 4)})"
            fields.extend([_number(ratio, 3), simulation])
        table.append([_label(cell), *fields])
    return [
        "## Randomized fallback",
        "Each new attempt independently chooses Fixed or TimeRich. Values divide mixture work "
        "per hit by Fixed work per hit. A ratio of 1 is parity. The 1.25 bound applies to "
        "expected update work under independent restarts and a solvable, positive-cost timeout. "
        "It does not bound elapsed time or the cost of any individual run.",
        _table(["Setting", "Ordinary exact", "Ordinary MC (SE)", "Shift exact", "Shift MC (SE)"], table),
        "Exact values use the [observed attempt distribution](fallback.csv). Each simulation "
        "resamples 100,000 attempts. Parentheses show Monte Carlo standard errors only. "
        "They exclude uncertainty from sampling training starts.",
    ]


def _gpu(directory, allow_missing):
    files = directory / "gpu_summary.csv", directory / "gpu_contrasts.csv"
    title = "## Apple Metal timing"
    if allow_missing and not any(p.exists() for p in files):
        return [title, "Device results are unavailable. No elapsed-time comparison can be made."]
    summary = _read(files[0], ("cell", "method"), product(CELLS, METHODS))
    comparisons = _read(files[1], ("cell", "reference"), product(CELLS, METHODS[:-1]))
    all_rows = [*summary.values(), *comparisons.values()]
    if len({r["wave"] for r in all_rows}) != 1 or any(
            r["split"] != "timing" or r["forest_seed"] != 0 for r in all_rows):
        raise ValueError("Cannot combine different GPU cohorts")
    primary, other = [], []
    for cell in CELLS:
        rows = {m: summary[cell, m] for m in METHODS}
        rich = rows["TimeRich"]
        errors = rich["prefix_mismatches"]
        for r in rows.values():
            if (r["target"] != rich["target"] or r["prefix_mismatches"] != errors or
                    r["n"] != 21 or not 0 <= r["solves"] <= 21 or
                    not _same(r["seconds_per_solve"], r["seconds"] / r["solves"] if r["solves"] else None)):
                raise ValueError(f"Inconsistent timing data for {cell}")
        changes = {}
        for ref in METHODS[:-1]:
            r = comparisons[cell, ref]
            if r["target"] != rich["target"]:
                raise ValueError(f"Inconsistent target for {cell}")
            changes[ref] = _contrast(r, rich["seconds_per_solve"], rows[ref]["seconds_per_solve"], 27)
        primary.append([_label(cell), _number(rich["seconds_per_solve"], 4),
                        *(changes[ref] for ref in REFERENCES)])
        other.append([_label(cell), changes["Progress"], changes["MissCheap"],
                      int(rich["solves"]), int(errors), _zero_methods(rows)])
    return [
        title,
        "These [synchronized deployments](gpu_summary.csv) time all attempts, including "
        "initialization, monitoring, probes, transfers, inference and abandoned work. "
        "Data loading, warm-up and policy fitting are excluded. The first numeric column "
        "gives TimeRich seconds per hit. Comparison columns give changes in percent.",
        _table(["Setting", "Seconds/hit", *REFERENCES], primary),
        _table(["Setting", "vs Progress (%)", "vs MissCheap (%)", "TimeRich hits",
                "Prefix mismatches", "Methods with zero hits"], other),
        "Each setting has 21 fresh starts on one M1 GPU. A prefix mismatch means policies "
        "differed in accuracy on a shared monitored prefix. Inspect mismatches before assuming "
        "identical trajectories. The [descriptive limits](gpu_contrasts.csv) use the 2.5th and "
        "97.5th percentiles of all 27 ordered paired resamples of three randomized order blocks. "
        "Three blocks on one device cannot establish a general speed advantage.",
    ]


def render(directory, *, allow_missing_gpu=False):
    """Return a standalone Markdown report beside the CSVs. Never write or refit."""
    directory = Path(directory)
    summary = _read(directory / "summary.csv", ("cell", "split", "forest_seed", "method"),
                    product(CELLS, SIZES, SEEDS, METHODS))
    contrasts = _read(directory / "contrasts.csv", ("cell", "split", "reference"),
                      product(CELLS, SIZES, REFERENCES))
    fallback = _read(directory / "fallback.csv", ("cell", "split"), product(CELLS, SIZES))
    for (cell, split, _, _), row in summary.items():
        n, solves = SIZES[split], row["solves"]
        if (row["n"] != n or not 0 <= solves <= n or row["spend"] < 0 or
                not 0 <= row["foregone"] <= row["warnings"] <= n-solves or
                not _same(row["cost"], row["spend"] / solves if solves else None) or
                not _same(row["zero_hit_upper95"], None if solves else 1-.05**(1/n)) or
                (row["secondary"] is None) != (solves == 0) or
                not 0 <= row["p_solve_160"] <= 1):
            raise ValueError(f"Inconsistent summary in {cell} {split}")
    sections = [*_primary(summary, contrasts), *_outcomes(summary, contrasts),
                *_sensitivity(summary), *_fallback(fallback), *_gpu(directory, allow_missing_gpu)]
    return "\n\n".join(sections) + "\n"
