"""Exploratory offline analysis of a common sequential rule. No training."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

from ceiling import diagnose
from optimizer import expected, fit

HERE = Path(__file__).resolve().parent


def train(paths, p):
    checks = []
    for row in paths:
        if row["task"] == p["task"]:
            for k in row["counts"][p["start"] // 10 - 1 :]:
                if k >= p["target"]:
                    break
                checks.append(k)
    if len(checks) != p["below_checks"]:
        raise ValueError("Unexpected number of calibration failures")
    return fit(6000, p["target"], list(range(512, 6000, 512)), checks)


def evaluate(rows, p, rule):
    full = {}
    misses = []
    skipped = 0
    for r in rows:
        if r["arm"] == "tail" and r["task"] == p["task"]:
            for check in r["checks"]:
                full[r["seed"], check["step"]] = check["count"]
    unseen = []
    for row in rows:
        if row["arm"] == "screen" and row["task"] == p["task"]:
            for check in row["checks"]:
                if check["images"] == 6000:
                    continue
                skipped += 1
                key = row["seed"], check["step"]
                if key not in full:
                    unseen.append(key)
                elif full[key] >= p["target"]:
                    misses.append(key)
    counts = np.asarray(list(full.values()))
    hit = counts >= p["target"]
    gain, prob, visits = expected(6000, counts, rule, include_looks=True)
    single = hypergeom.cdf(p["cutoff"], 6000, counts, p["prefix"])
    delta = visits.sum() - len(counts)
    price = (gain.sum() - (6000 - p["prefix"]) * single.sum()) / delta if delta > 0 else None
    return dict(
        expected_active_looks=float(visits.sum()),
        break_even_images_per_extra_look=float(price) if price is not None else None,
        rejected_prefixes=skipped,
        first_hit_misses=misses,
        later_rejections_without_control=unseen,
        predicted_images_saved_only_failures=float(gain[~hit].sum()),
        predicted_images_saved_gross=float(gain.sum()),
        predicted_first_misses=float(prob[hit].sum()),
        single_predicted_first_misses=float(single[hit].sum()),
    )


def read(name):
    return [json.loads(line) for line in (HERE / name).read_bytes().splitlines()]


def main():
    paths = read("calibration/paths.jsonl")
    policies = json.loads((HERE / "calibration/policy.json").read_bytes())
    fitted = {k: train(paths, p) for k, p in policies.items()}
    rows = read("results/attempts.jsonl")
    result = diagnose(rows, policies)
    for task, p in policies.items():
        rule = fitted[task]
        estimate = evaluate(rows, p, rule)
        if estimate["predicted_images_saved_gross"] > result[task]["dp_upper_images"] + 0.001:
            raise ValueError("Computed ceiling exceeded")
        controls = [r for r in rows if r["task"] == task and r["arm"] in ("tail", "twin")]
        validation = sum(r["validation_ns"] for r in controls)
        wall = sum(r["wall_ns"] for r in controls)
        share = validation / wall
        per_image = validation / (2 * result[task]["tail_images"])
        result[task].update(
            rule=rule,
            replay=estimate,
            linear_price_model=dict(
                validation_share=share,
                max_savings_pct=share * result[task]["dp_upper_pct"],
                equivalent_ns_per_image=per_image,
                break_even_ms_per_extra_look=per_image
                * estimate["break_even_images_per_extra_look"]
                / 1e6,
            ),
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
