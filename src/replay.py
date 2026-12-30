"""Read-only audit from CSVs and frozen choices. Requires NumPy only.

Scores and hit times are inputs. This checks policy selection and inference
without fitting models, simulating networks or importing the study pipeline.
"""
from collections import defaultdict
import csv
import hashlib
import json
from math import isclose
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/study"
BASE = ("Timeout", "Matched", "History", "Late", "Curvature", "Width", "Weights", "Tangent")
TRANSFER = ("TransferMatched", "TransferCurvature")
REFS = ("Timeout", "Matched")


def table(file, *keys):
    groups = defaultdict(list)
    with (OUT / file).open(newline="") as f:
        for row in csv.DictReader(f):
            groups[tuple(row[k] for k in keys)].append(row)
    return groups


def check(row, **expected):
    for key, value in expected.items():
        actual = row[key]
        valid = actual == "" if value is None else (
            actual != "" and isclose(float(actual), value, abs_tol=1e-10, rel_tol=1e-12))
        if not valid:
            raise ValueError(f"{key} expected {value}, got {actual} in {row}")


def auc(score, failed):
    """Fraction of positive/negative pairs ranked correctly, half credit for ties."""
    positive = score[failed & np.isfinite(score)]
    negative = np.sort(score[~failed & np.isfinite(score)])
    if len(positive) and len(negative):
        ranks = sum(np.searchsorted(negative, positive, side=s) for s in ("left", "right"))
        return ranks.mean() / (2 * len(negative))


def attempts(method, hit, score, t, p, threshold, cutoff):
    stop = np.minimum(cutoff, hit)
    measured = (stop > t) & (method != "Timeout")
    warning = measured & (score >= threshold)
    stop = np.where(warning, t, stop)
    probes = 0
    if method == "Tangent":
        probes = np.minimum(stop, t)
        measured = probes > 0
    if method in ("Width", "Curvature", "TransferCurvature"):
        probes = measured
    return stop + 2*p*probes, stop == hit, warning, measured, stop


def check_choice(method, hit, score, t, p, deadline, choice):
    cuts = np.array(sorted({*range(1000, 8001, 100), 10000, 15000, 20000, deadline}))
    values = score[np.isfinite(score)]
    levels = np.quantile(values, np.linspace(.2, .98, 40)) if values.size else []
    best, threshold, cutoff = np.inf, 2., deadline
    for level in [*levels, 2.]:
        cost, solved, *_ = attempts(method, hit, score, t, p, level, cuts[:, None])
        for spend, count, limit in zip(cost.sum(1), solved.sum(1), cuts):
            if count and spend/count < best:
                best, threshold, cutoff = spend/count, level, limit
    check(choice, threshold=threshold, cutoff=cutoff)


def percent(cost, ref):
    if cost is not None and ref:
        return 100 * (cost - ref) / ref


def check_intervals(data, costs, contrasts, key, seed, repeats):
    # Weight each start by its multiplicity in each paired sample. Reconstruct
    # ratios directly from integer totals, independent of the point estimates.
    matrix = np.column_stack([x for k in ("Curvature", *REFS) for x in data[k][:2]])
    draws = {ref: [] for ref in REFS}
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        sample = rng.choice(len(matrix), len(matrix))
        totals = np.bincount(sample, minlength=len(matrix)) @ matrix
        c, n = totals[:2]
        for ref, (r, m) in zip(REFS, totals[2:].reshape(2, 2)):
            if n and r and m:
                draws[ref].append(100 * (c*m - r*n) / (r*n))
    for ref, values in draws.items():
        low, high = None, None
        if repeats and len(values) == repeats:
            low, high = np.percentile(values, [.25, 99.75])
        row, = contrasts.pop((*key, ref))
        check(row, pct=percent(costs["Curvature"], costs[ref]), low=low, high=high,
              valid_boot=len(values), n_boot=repeats)


def check_summary(data, scores, failed, summary, key, price):
    costs = {k: cost.sum()/ok.sum() if ok.any() else None for k, (cost, ok, *_) in data.items()}
    for method, (_, ok, warn, measured, steps) in data.items():
        n, probes = int(ok.sum()), int(measured.sum())
        free = paid = timeout = matched = None
        if method in ("Curvature", "TransferCurvature") and n:
            free = steps.sum()/n
            paid = free + price*probes/n
            ref = costs["Matched" if method == "Curvature" else "TransferMatched"]
            if probes and costs["Timeout"] is not None:
                timeout = (costs["Timeout"] - free)*n/probes
            if probes and ref is not None:
                matched = (ref - free)*n/probes
        row, = summary.pop((*key, method))
        check(row, n=len(ok), failures=failed.sum(), solves=n, success_rate=ok.mean(),
              warnings=warn.sum(), foregone=warn[~failed].sum(), measured_rate=measured.mean(),
              auc=auc(scores[method], failed), cost=costs[method],
              vs_timeout_pct=percent(costs[method], costs["Timeout"]), free_cost=free,
              measured_cost=paid, break_even_timeout=timeout, break_even_matched=matched)
    return costs


def main():
    frozen = json.loads((OUT / "freeze.json").read_text())
    for file in ("configs/study.json", "results/study/policy.json",
                 "results/study/prices.csv", "results/study/development.csv"):
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != frozen[file]:
            raise ValueError(f"Changed frozen input: {file}")
    cfg = json.loads((ROOT / "configs/study.json").read_text())
    policy = json.loads((OUT / "policy.json").read_text())
    source = cfg["settings"][0][0]
    prices = table("prices.csv", "setting")
    summary = table("summary.csv", "setting", "split", "method")
    contrasts = table("contrasts.csv", "setting", "split", "reference")
    sizes = (cfg["development_fit"] + cfg["development_tune"], cfg["evaluation"],
             cfg["low_radius_evaluation"])
    records = table("development.csv", "setting", "split")
    records.update(table("evaluation.csv", "setting", "split"))
    choices = checked = intervals = 0
    for i, (name, _, deadline) in enumerate(cfg["settings"]):
        d, m, _ = map(int, name.split("_")[1].split("-"))
        p = m*(d+2)+1
        timing, = prices.pop((name,))
        price = float(timing["spectrum_us"])/float(timing["gradient_us"])
        check(timing, p=p, price=price)
        for split, size in enumerate(sizes):
            if split == 2 and not i:
                continue
            key = (name, str(split))
            rows = records.pop(key)
            if [int(r["index"]) for r in rows] != list(range(size)):
                raise ValueError(f"Missing, duplicate or unordered starts in {key}")
            hit = np.array([int(r["hit"]) if r["hit"] else deadline+1 for r in rows])
            if any(r["hit"] and not 0 <= int(r["hit"]) <= deadline for r in rows):
                raise ValueError(f"Invalid first hit in {key}")
            methods = BASE
            if split == 0 and not i:
                methods += ("TransferCurvature",)
            if split == 1 and i:
                methods += TRANSFER
            data, scores = {}, {}
            for method in methods:
                t = 1000 if method == "Late" else cfg["warning_step"]
                score = np.array([float(r.get(method) or "nan") for r in rows])
                eligible = (hit > t) & (method != "Timeout")
                if not np.array_equal(np.isfinite(score), eligible) or np.any((score < 0) | (score > 1)):
                    raise ValueError(f"Score coverage or range failed for {key} {method}")
                setup = source if method in TRANSFER else name
                choice = policy[setup]["Matched" if method == "TransferMatched" else method]
                if split == 0:
                    fit = cfg["development_fit"]
                    check_choice(method, hit[fit:], score[fit:], t, p, deadline, choice)
                    choices += 1
                else:
                    scores[method] = score
                    data[method] = attempts(method, hit, score, t, p, **choice)
            if split:
                costs = check_summary(data, scores, hit > deadline, summary, key, price)
                repeats = cfg["bootstrap"] if split == 1 else 0
                check_intervals(data, costs, contrasts, key, 20261230+100*split+i, repeats)
                checked += len(data)
                intervals += len(REFS) if repeats else 0
    if records or summary or contrasts or prices:
        raise ValueError("Unexpected rows remain in the input tables")
    print(f"Verified {choices} frozen choices, {checked} summary rows and {intervals} paired intervals.")


if __name__ == "__main__":
    main()
