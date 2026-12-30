"""Build the fixed-target schedule diagnostics from complete training logs."""

from fractions import Fraction

from schedules import analyze_many, boundaries

TARGETS = {"cifar10": (200, 300, 400), "cifar100": (40, 80, 120)}
CELLS = [(task, model) for task in TARGETS for model in ("plain", "residual")]
FIXED = {"0.05": (20, 1), "0.25": (4, 1), "1": (1, 1), "4": (1, 4)}


def _group(rows):
    groups = {key: [] for key in CELLS}
    for row in rows:
        key = row["task"], row["model"]
        if key not in groups or type(row["seed"]) is not int:
            raise ValueError("Unexpected task, model or seed")
        for field, size in (("a_hits", 17), ("b_hits", 17), ("update_ns", 16), ("a_ns", 17)):
            values = row[field]
            if len(values) != size or any(type(v) is not int for v in values):
                raise ValueError(f"Expected {size} integer entries for {field}")
            if field.endswith("_hits"):
                if any(v < 0 or v > 1000 for v in values):
                    raise ValueError("Correct counts must lie in [0,1000]")
            elif min(values) <= 0:
                raise ValueError("Expected positive timings")
        groups[key].append(row)
    for key, cell in groups.items():
        if len(cell) != 16 or len({r["seed"] for r in cell}) != 16:
            raise ValueError(f"Expected 16 distinct starts for {key}")
    return groups


def _timing(cell):
    """Pool every sample including first use. Exact half ties round to even."""
    result = {}
    for name, field in (("interval", "update_ns"), ("check", "a_ns")):
        values = sorted(x for r in cell for x in r[field])
        mid = len(values) // 2
        result[name + "_median_ns"] = round(Fraction(values[mid - 1] + values[mid], 2))
        result[name + "_total_ns"] = sum(values)
        result[name + "_count"] = len(values)
    return result


def _block(task, model, cell):
    timing = _timing(cell)
    measured = timing["interval_median_ns"], timing["check_median_ns"]
    prices = {"measured": measured, **FIXED}
    for panel in ("A", "B"):
        for target in TARGETS[task]:
            bits = [[k >= target for k in r[panel.lower() + "_hits"]] for r in cell]
            limits = boundaries(bits)
            results = analyze_many(bits, prices.values())
            for price, analysis in zip(prices, results, strict=True):
                yield {
                    "task": task,
                    "model": model,
                    "panel": panel,
                    "target": target,
                    "primary": target == TARGETS[task][1],
                    "price": price,
                    "timing": timing,
                    "boundaries": limits,
                    "analysis": analysis,
                }


def _robust_loss(analysis):
    winner, oracle = analysis["winner"], analysis["persistent_oracle"]
    return oracle["work"] * winner["solves"] > winner["work"] * oracle["solves"]


def _cost(schedule):
    if schedule is None:
        return "—"
    if not schedule["solves"]:
        return "∞"
    return f"{schedule['cost'] / 1e6:,.2f}"


def _limit(value):
    return "∞" if value is None else str(Fraction(*value))


def _primary_row(record):
    x, lim = record["analysis"], record["boundaries"]
    name = f"{record['task'].upper()} {record['model']} {record['panel']}"
    prices = f"{x['a'] / 1e6:.3g} / {x['v'] / 1e6:.3g}"
    values = [name, prices, str(x["dense"]["solves"])]
    for key in ("dense", "reference", "four", "periodic", "winner", "persistent"):
        values.append(_cost(x[key]))
    values.append(str(x["persistent"]["lost"]) if x["persistent"] else "—")
    values.append(f"{_limit(lim['persistent'])} → {_limit(lim['actual'])}" if lim else "—")
    return "| " + " | ".join(values) + " |"


def _counts(price, records):
    valid = [r["analysis"] for r in records if r["price"] == price and r["boundaries"]]
    counts = [
        len(valid),
        sum(x["support_optimal"] for x in valid),
        sum(x["immediate_certified"] for x in valid),
        sum(x["nonlocal"] for x in valid),
        sum(x["joint_deletion"] for x in valid),
        sum(x["persistent_ties"] > 1 for x in valid),
        sum(not x["persistent_optimal"] for x in valid),
        sum(_robust_loss(x) for x in valid),
    ]
    return f"| {price} | " + " | ".join(map(str, counts)) + " |"


def _markdown(records):
    measured = [r for r in records if r["price"] == "measured"]
    main = [r for r in measured if r["primary"]]
    eligible = [r["analysis"] for r in main if r["boundaries"]]
    lost = sum(x["persistent"]["lost"] > 0 for x in eligible)
    worse = sum(not x["persistent_optimal"] for x in eligible)
    robust = sum(_robust_loss(x) for x in eligible)
    limits = [r["boundaries"] for r in measured if r["boundaries"]]
    shifted = sum(b["actual"] != b["persistent"] for b in limits)
    return "\n".join(
        [
            "## Fixed validation schedules",
            "",
            "The main targets are 30% on CIFAR-10 and 8% on CIFAR-100. Each cost is modeled "
            "milliseconds per detected start across all 16 starts, including failed work. "
            "Interval and check prices are cell medians in ms for ten updates and one A check. "
            "Both panels use those prices. Only selected checks and training through the "
            "observed stop are charged. B checks and training-loss audits add no separate charge.",
            "",
            "| Cell and panel | Interval / check | Dense hits | Dense | Support | Every 4 | "
            "Best period | Best | Persist | Lost | Limit, persistent → actual |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *(_primary_row(r) for r in main),
            "",
            "Best searches all 32,768 schedules. Best period searches strides 1–16. "
            "Persist optimizes assuming that hits last, then uses that same mask on actual rows. "
            "Lost counts detections it misses relative to dense monitoring. Each corresponds to "
            "6.25 percentage points of starts. An infinite cost means zero detections. "
            "A dash means no dense hit and no finite choice. The limit is the largest check "
            "price divided by interval price for which support is optimal.",
            "",
            f"Of {len(eligible)} main comparisons with a dense hit, persistence missed detections "
            f"in {lost} and had higher cost than the best actual schedule in {worse}. "
            f"In {robust}, even choosing the best actual outcome among all persistence ties "
            "left excess cost. This last choice uses hindsight.",
            "",
            "### Sensitivity across targets",
            "",
            "Each price covers 24 combinations of dataset, model, panel and target. "
            "Targets are 20%, 30%, 40% on CIFAR-10 and 4%, 8%, 12% on CIFAR-100. "
            f"Across {len(limits)} combinations with a dense hit, using the complete log "
            f"raised the support price limit in {shifted}. Counts share paths and are descriptive.",
            "",
            "| Check / interval | Eligible | Support optimal | Certified | Nonlocal | "
            "Joint deletion | Persistence ties | Persist worse | Worse under every tie break |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            *(_counts(p, records) for p in ("measured", *FIXED)),
            "",
            "Eligible requires at least one dense hit. Certified uses only misses at the next "
            "support point. Nonlocal counts improvements over support missed by every single "
            "deletion. Joint deletion counts the subset achievable by deletions alone. "
            "Persistence ties count cases with multiple optimal masks under that assumption. "
            "Ordinary ties use the smallest mask. These are in-sample comparisons using "
            "component prices. They do not measure end-to-end speed.",
        ]
    )


def schedule_report(rows):
    """Return 120 nested JSON-ready records and a Markdown summary."""
    groups = _group(rows)
    records = [
        record for (task, model), cell in groups.items() for record in _block(task, model, cell)
    ]
    return records, _markdown(records)
