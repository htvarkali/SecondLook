"""Independent, read-only check of SecondLook's full frozen experiment. Requires NumPy.

Use --freeze-only to stop before opening evaluation outputs. Pass the digest from
the published freeze via --predictions-sha256 to anchor the local file hashes.
Bootstrap intervals and recorded decisions are reproduced, not wall-clock times.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from functools import lru_cache
from pathlib import Path

import numpy as np


N = 6000
GRID = list(range(512, N, 512))
NETS = "quarter half plain residual wide cpu-quarter vit".split()
STREAMS = "plain-noisy100 plain-tiny200 residual-noisy100 residual-tiny200".split()
CELLS = list(itertools.product(NETS, STREAMS))
ARMS = ["full", "single", "adaptive", "imageonly"]
REPLAY = ARMS[:3] + ["late_hindsight", "late_prior", "late_hindsight_adaptive"]
SEEDS = dict(zip(("panel weights training_data price_order drift_order predict_bootstrap "
                  "checks cell_order arm_order replay_chain replay_order analysis replay_bootstrap "
                  "synthetic_counts").split(), range(20261, 20275)))
CONFIG = dict(smoke=None, networks=NETS, streams=STREAMS, price_reps=12, drift_reps=4,
              warm_passes=2, cpu_threads=4, mps_host_threads=1, predict_boot=2000,
              eval_checks=160, analysis_boot=10000, train_pool=3200, batch=64, block=10,
              budget=240, replay_starts=36)


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def check(actual, expected, key):
    """Check specified fields. Require exact integers and booleans, allow float rounding."""
    if isinstance(expected, dict):
        for k, v in expected.items():
            check(actual[k], v, f"{key}.{k}")
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f"Length mismatch for {key}")
        for i, v in enumerate(expected):
            check(actual[i], v, f"{key}[{i}]")
    else:
        if isinstance(expected, float):
            ok = math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-10)
        else:
            ok = actual == expected and isinstance(actual, bool) == isinstance(expected, bool)
        require(ok, f"{key}: found {actual!r}, expected {expected!r}")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def target(stream):
    return 486 if stream.endswith("noisy100") else 117


@lru_cache(None)
def coefficients(n, t):
    row = [1]
    for k in range(1, t + 1):
        row.append(row[-1] * (n + 1 - k) // k)
    return row


def exact_risk(first, table, t):
    """Count binary words with exactly T ones whose first rejection is at each prefix.

    For x successes in n samples, any such prefix has probability
    C(N-n, K-x)/C(N,K), nonincreasing over K >= T if x(N+1) <= n(T+1).
    Check the condition at every reject action, then certify risk at T by integers.
    """
    require(first in GRID, "Invalid starting length")
    for n, row in table.items():
        for x, a in enumerate(row):
            if a == -1:
                require(x < t and x * (N + 1) <= n * (t + 1), f"Unsafe reject {n}, {x}")
            else:
                require(a == 0 or (a in GRID and a > n), f"Invalid action {n}, {x}, {a}")
    # Only nontrivial action states need propagate. Counts >= T cannot reject later.
    counts = {n: [0] * min(t, len(row)) for n, row in table.items()}
    counts[first] = coefficients(first, t)[:len(counts[first])]
    total = 0
    for n in GRID:
        for x, ways in enumerate(counts[n]):
            if not ways:
                continue
            a = table[n][x]
            if a == -1:
                total += ways * coefficients(N - n, t)[t - x]
            elif a:
                add = coefficients(a - n, t)
                for y in range(x, min(x + a - n + 1, len(counts[a]))):
                    counts[a][y] += ways * add[y - x]
    denom = math.comb(N, t)
    require(100 * total <= denom, f"Risk above 1%: {total / denom}")
    return total / denom


def policy(spec, arm, adaptive, t):
    if arm == "adaptive":
        encoded = adaptive
        check(encoded, dict(first=spec["first"], lengths=GRID), arm)
    else:
        n, c = spec["n"], spec["cutoff"]
        rows = [[[-1, c + 1]] if m == n and c >= 0 else [] for m in GRID]
        encoded = dict(first=n, lengths=GRID, rows=rows)
    digest = sha(json.dumps(encoded, separators=(",", ":")).encode())
    check(spec["policy_sha256"], digest, arm)
    check(len(encoded["rows"]), len(GRID), arm)
    table = {}
    for n, runs in zip(GRID, encoded["rows"]):
        require(all(0 < k <= N for _, k in runs), f"Invalid run at {n}")
        table[n] = [a for a, k in runs for _ in range(k)]
    first = encoded["first"]
    risk = exact_risk(first, table, t)
    check(spec["worst_risk"], risk, arm)
    if arm == "adaptive":
        check(spec["risk_at_target"], risk, arm)
    return (first, table), risk


def freeze(out, project, anchor):
    raw = (out / "predictions.json").read_bytes()
    p, digest = json.loads(raw), sha(raw)
    if anchor:
        check(digest, anchor.lower(), "published predictions digest")
    blob = (out / "policies.json").read_bytes()
    pols = json.loads(blob)
    prices = (out / "prices.json").read_bytes()
    check(p, dict(config=CONFIG, seeds=SEEDS, prices_sha256=sha(prices),
                  policies_sha256=sha(blob)), "predictions")
    check(json.loads(prices), dict(config=CONFIG, seeds=SEEDS), "prices")
    check(pols["prices_sha256"], sha(prices), "policies")
    required = {f"{n}|{s}" for n, s in CELLS}
    require(set(p["cells"]) == set(pols["adaptive"]) == required, "Wrong frozen cells")
    require(set(p["replay"]) == set(STREAMS), "Wrong frozen replay streams")
    datasets, hashes = {}, {}
    for s in STREAMS:
        model, task = s.split("-")
        study, arm = ("plaincheck", "packed") if model == "plain" else ("replicate", "full")
        for kind, source, name in [("calibration", "readcost", "full"), ("evaluation", study, arm)]:
            blob = (project / source / "results" / "attempts.jsonl").read_bytes()
            hashes[f"{s}/{kind}"] = sha(blob)
            entries = [r for r in map(json.loads, blob.splitlines()) if r["task"] == task
                       and r["arm"] == name and r.get("model", model) == model]
            require(entries and len({r["seed"] for r in entries}) == len(entries), f"Seeds {s}")
            require(all(c["images"] == N for r in entries for c in r["checks"]), f"Panel size {s}")
            datasets[s, kind] = sorted(entries, key=lambda r: r["seed"])
    require(hashes == p["inputs_sha256"], "Wrong archived input hashes")
    rules, risks = {}, []
    for cid in sorted(required):
        cell = p["cells"][cid]
        for arm in ARMS[1:]:
            spec = cell["arms"][arm]
            pol, risk = policy(spec, arm, pols["adaptive"][cid], target(cid))
            rules[cid, arm] = pol
            risks.append(risk)
            check(spec["saving"], 100 * (1 - spec["predicted_us"] /
                  cell["arms"]["full"]["predicted_us"]), f"{cid} {arm} price ratio")
        single = cell["arms"]["single"]
        lo, hi = single["interval"]
        check(cell, dict(point_rule="screen" if single["saving"] > 0 else "full",
                         rule="screen" if lo > 0 else "full" if hi < 0 else "abstain"), cid)
    report = dict(predictions_sha256=digest, pinned=bool(anchor), policies_certified=len(risks),
                  worst_exact_per_check_risk=max(risks))
    return p, datasets, rules, report


def prefixes(rng, k):
    xs, x, start = {}, 0, 0
    for n in GRID + [N]:
        x += int(rng.hypergeometric(k - x, N - start - k + x, n - start))
        start = n
        xs[n] = x
    return xs


def path(rule, xs):
    n, table = rule
    parts = []
    while n:
        parts.append(str(n // 512))
        n = table[n][xs[n]] if xs[n] < len(table[n]) else 0
        if n == -1:
            return ".".join(parts) + "r"
    return ".".join(parts) + ".F"


def read_rows(file, digest):
    with file.open(newline="") as f:
        head = f.readline()
        require(head.startswith("# "), f"Missing metadata in {file}")
        check(json.loads(head[2:]), dict(seeds=SEEDS, predictions_sha256=digest), str(file))
        return list(csv.DictReader(f))


def interval(values):
    return np.percentile(values, [2.5, 97.5]).tolist()


def paired(times, i):
    t = np.asarray(times, dtype=np.int64)
    require(np.all(t > 0), "Nonpositive elapsed time")
    n = len(t)
    w = np.random.default_rng([20272, i]).multinomial(n, [1/n] * n, 10000)
    totals, samples = t.sum(axis=0), w @ t
    return totals.tolist(), samples, (100 * (1 - totals / totals[0])).tolist(), [
        interval(100 * (1 - col / samples[:, 0])) for col in samples.T]


def verify_cells(out, digest, p, datasets, rules, summary):
    order, shuffle = np.random.default_rng(20268), np.random.default_rng(20269)
    expected = {net: [] for net in NETS}
    for h in range(2):
        for idx in order.permutation(len(CELLS)):
            net, s = CELLS[idx]
            for c in range(80 * h, 80 * (h + 1)):
                expected[net].append((s, h, c, "".join("fsai"[j] for j in shuffle.permutation(4))))
    observed = {}
    for net in NETS:
        rows = read_rows(out / f"rows_{net}.csv", digest)
        require([(r["s"], int(r["h"]), int(r["c"]), r["o"]) for r in rows] == expected[net],
                f"Wrong order or incomplete rows {net}")
        for s in STREAMS:
            observed[net, s] = [r for r in rows if r["s"] == s]
    measured, misses = {}, 0
    for i, (net, s) in enumerate(CELLS):
        cid = f"{net}|{s}"
        rng = np.random.default_rng([20267, i])
        pool = [c["count"] for r in datasets[s, "evaluation"] for c in r["checks"]]
        data = observed[net, s]
        for r, k in zip(data, rng.choice(pool, size=160)):
            xs = prefixes(rng, int(k))
            check(r["K"], str(k), cid)
            check(r["x"], ";".join(str(xs[n]) for n in GRID), cid)
            for tag, arm in zip("sai", ARMS[1:]):
                check(r[tag + "_p"], path(rules[cid, arm], xs), f"{cid} {arm} {r['c']}")
        times = [[int(r[tag + "_us"]) for tag in "fsai"] for r in data]
        total, _, saving, ci = paired(times, i)
        measured[cid] = dict(zip(ARMS, saving))
        for j, arm in enumerate(ARMS):
            rejected = [r for r in data if r.get("fsai"[j] + "_p", "").endswith("r")]
            missed = sum(int(r["K"]) >= target(s) for r in rejected)
            misses += missed
            pred = p["cells"][cid]["arms"][arm]
            check(summary["cells"][cid]["arms"][arm],
                  dict(total_us=total[j], measured=saving[j], measured_interval=ci[j],
                       predicted=pred["saving"], predicted_interval=pred["interval"],
                       rejected=len(rejected), misses=missed), f"{cid} {arm}")
    return measured, misses


def endpoints(cells, measured):
    x, y, sign, cautious, sure = [], [], [], [], []
    for cid, obs in measured.items():
        arms = cells[cid]["arms"]
        for a in ["single", "adaptive"]:
            x.append(arms[a]["saving"])
            y.append(obs[a])
            lo, hi = arms[a]["interval"]
            require(math.isfinite(lo) and math.isfinite(hi) and lo <= hi, f"Invalid CI {cid} {a}")
            if not lo <= 0 <= hi:
                sure.append((lo > 0, obs[a] > 0))
        sign.append(100 - obs["single"] if arms["single"]["saving"] > 0 else 100)
        cautious.append(100 - obs["single"] if arms["single"]["interval"][0] > 0 else 100)
    wins = sum(a for a, _ in sure)
    agree = sum(a == b for a, b in sure)
    n = len(sure)
    mx, my = statistics.mean(x), statistics.mean(y)
    var = sum((v - mx)**2 for v in x)
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / var if var else None
    error = statistics.median(abs(a - b) for a, b in zip(x, y))
    alternatives = {f"always_{a}": statistics.mean(100 - z[a] for z in measured.values())
                    for a in ("single", "imageonly")}
    alternatives["never"] = 100
    rule = statistics.mean(sign)
    return dict(P1=dict(pairs=n, predicted_save=wins, predicted_lose=n-wins, agree=agree,
                        informative=min(wins, n-wins) >= 4, met=n > 0 and 10 * agree >= 9 * n),
                P2=dict(pairs=len(x), slope=slope, median_abs_error=error,
                        met=slope is not None and .8 <= slope <= 1.2 and error <= 3),
                P3=dict(sign_rule_percent_of_full=rule, cautious_rule_percent_of_full=statistics.mean(cautious),
                        alternatives=alternatives, met=rule <= min(alternatives.values())))


def verify_replay(out, digest, p, datasets, rules, summary):
    order = np.random.default_rng(20271)
    positions = {int(k): np.argsort(order.permutation(6)).tolist() for k in order.permutation(144)}
    passes = {"L1": [], "L2": []}
    diffs, misses = {}, {}
    for d, s in enumerate(STREAMS):
        cid = f"{s.split('-')[0]}|{s}"
        starts = datasets[s, "evaluation"][:36]
        early, prior = [min(r["stop"] for r in group if r["solved"])
                        for group in [starts, datasets[s, "calibration"]]]
        assumed = sum(bool(r["solved"]) and r["stop"] < prior for r in starts)
        info = p["replay"][s]
        check(info, dict(starts=36, early_hindsight=early, early_prior=prior, assumed_starts=assumed), s)
        data = read_rows(out / f"replay_{s}.csv", digest)
        lookup = {(int(r["seed"]), r["arm"]): r for r in data}
        require(len(data) == len(lookup) == 216 and len(starts) == 36, f"Incomplete replay {s}")
        times, missed = [], [0] * 6
        for i, start in enumerate(starts):
            rng = np.random.default_rng([20270, d, i])
            full = [(c["step"], c["count"]) for c in start["checks"]]
            late = [(n, k) for n, k in full if n >= early]
            ends_early = bool(start["solved"]) and start["stop"] < prior
            prospective = ([(prior, full[-1][1])] if ends_early else
                           [(n, k) for n, k in full if n >= prior])
            chains = {n: prefixes(rng, k) for n, k in sorted(full)}
            times.append([])
            for j, plan in enumerate([full, full, full, late, prospective, late]):
                arm = REPLAY[j]
                row = lookup[start["seed"], arm]
                policy_name = "adaptive" if j == 5 else arm
                textual, miss, end = [], 0, 0
                for count, (n, k) in enumerate(plan, 1):
                    end = n
                    if policy_name in ["single", "adaptive"]:
                        textual.append(path(rules[cid, policy_name], chains[n]))
                        if textual[-1].endswith("r") and k >= target(s):
                            miss = 1
                            break
                fields = dict(pos=positions[d * 36 + i][j], updates=end, checks=count if plan else 0,
                              miss=miss, assumed=int(ends_early), skipped=len(full)-len(late),
                              stop=start["stop"])
                check(row, dict(stream=s, paths="|".join(textual), **{k: str(v) for k, v in fields.items()}),
                      f"{s} {start['seed']} {arm}")
                missed[j] += miss
                times[-1].append(int(row["us"]))
        totals, samples, savings, cis = paired(times, 100 + d)
        result = summary["replay"][s]
        check(result, dict(starts=36, late_prior_assumed_starts=assumed), s)
        misses[s] = dict(zip(REPLAY, missed))
        for j, a in enumerate(REPLAY):
            pred = info["arms"][a]
            check(result["arms"][a], dict(total_s=totals[j]/1e6, saving=savings[j], interval=cis[j],
                  predicted_total_s=pred["total_us"]/1e6, predicted_saving=pred["saving"],
                  predicted_interval=pred["interval"], misses=missed[j]), f"{s} {a}")
        diffs[s] = {}
        for label, j in [("L1", 2), ("L2", 5)]:
            ci = interval(samples[:, j] - samples[:, 3])
            value = dict(total_us=totals[j] - totals[3], interval=ci)
            check(result[REPLAY[j] + "_minus_late_hindsight"], value, f"{s} {label}")
            diffs[s][label] = value
            if s.startswith("residual"):
                passes[label].append(ci[1] < 0)
                check(result[label], ci[1] < 0, f"{s} {label}")
    return {k: dict(streams=len(v), met=all(v)) for k, v in passes.items()}, diffs, misses


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
    cli.add_argument("--results", type=Path, help="Directory containing predictions.json and raw records")
    cli.add_argument("--predictions-sha256", help="Expected digest of the reviewed predictions file")
    cli.add_argument("--freeze-only", action="store_true")
    args = cli.parse_args()
    out = args.results or args.project / "synthesis/dial/results"
    p, datasets, rules, report = freeze(out, args.project, args.predictions_sha256)
    if not args.freeze_only:
        digest = report["predictions_sha256"]
        summary = json.loads((out / "summary.json").read_bytes())
        for tag, record in [("summary", summary), ("drift", json.loads((out / "prices_drift.json").read_bytes()))]:
            check(record, dict(config=CONFIG, seeds=SEEDS, predictions_sha256=digest), tag)
        measured, count = verify_cells(out, digest, p, datasets, rules, summary)
        declared = endpoints(p["cells"], measured)
        late, differences, missed = verify_replay(out, digest, p, datasets, rules, summary)
        declared.update(late)
        check(summary["declared"], declared, "declared")
        report.update(declared=declared, p1_conclusive=declared["P1"]["informative"],
                      paired_checks=4480, check_arm_misses=count, replay_starts=144,
                      replay_arm_misses=missed, paired_differences_us=differences)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
