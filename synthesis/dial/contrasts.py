"""Secondary summaries added after seeing the primary results. No new timing."""
from pathlib import Path
import csv
import json
from statistics import mean, median

import numpy as np

DATA = Path(__file__).resolve().parent / "results"


def rows(path):
    with path.open() as f:
        if not f.readline().startswith("# "):
            raise ValueError(f"Missing metadata in {path.name}")
        yield from csv.DictReader(f)


def paired_saving(stream):
    records = {}
    for r in rows(DATA / f"replay_{stream}.csv"):
        entry = records.setdefault(int(r["seed"]), {})
        if r["arm"] in entry:
            raise ValueError("Duplicate arm")
        entry[r["arm"]] = int(r["us"])
    if len(records) != 36 or any(len(arms) != 6 for arms in records.values()):
        raise ValueError("Incomplete replay")
    times = np.array([[arms["adaptive"], arms["single"]] for _, arms in sorted(records.items())])
    n = len(times)
    # Percentile intervals over paired starts. No resampling of task or device.
    idx = np.random.default_rng(62783).integers(n, size=(20000, n))
    draws = times[idx].sum(axis=1)
    point = 100 * (1 - times[:, 0].sum()/times[:, 1].sum())
    low, high = np.quantile(100 * (1 - draws[:, 0]/draws[:, 1]), [.025, .975])
    return {"percent": float(point), "lower": float(low), "upper": float(high)}


def summaries():
    summary = json.loads((DATA / "summary.json").read_text())
    cells = list(summary["cells"].values())
    comparisons = [row["arms"][a] for row in cells for a in ("single", "adaptive")]
    passing = missed = 0
    for path in sorted(DATA.glob("rows_*.csv")):
        for row in rows(path):
            if int(row["K"]) >= (486 if row["s"].endswith("noisy100") else 117):
                passing += 1
                missed += any(row[arm+"_p"].endswith("r") for arm in ("s", "a", "i"))
    drift = summary["price_drift"]
    moved = [v for d in drift.values() for k, v in d["over_10_percent"].items() if k.startswith("chunk")]
    return {
        "scope": "Descriptive post hoc. Ratios of total time with paired starts within streams.",
        "whole_loop_adaptive_vs_single": {s: paired_saving(s) for s in summary["replay"]},
        "cells": len(cells),
        "adaptive_faster_than_single": sum(r["arms"]["adaptive"]["total_us"] <
                                           r["arms"]["single"]["total_us"] for r in cells),
        "percent_of_full": {arm: mean(row["arms"][arm]["time_percent_of_full"] for row in cells)
                            for arm in ("single", "adaptive", "imageonly")},
        "passing_checks": passing,
        "passing_checks_rejected_by_any_arm": missed,
        "misses_by_arm": {arm: sum(row["arms"][arm]["misses"] for row in cells)
                          for arm in ("single", "adaptive", "imageonly")},
        "median_absolute_points": {k: median(abs(v[k]) for v in comparisons)
                                   for k in ("count_shift", "price_error")},
        "chunk_means_moving_over_ten_percent": len(moved),
        "maximum_absolute_chunk_change": max(map(abs, moved), default=0),
        "settings_with_any_price_moving_over_ten_percent":
            sum(d["max_abs"] > .10 for d in drift.values()),
    }


if __name__ == "__main__":
    print(json.dumps(summaries(), indent=2))
