"""Replay the warm study from sealed receipts, without a native binary or training.

All-campaign estimates include the cold start. Intervals apply only to the
nineteen subsequent campaigns, paired across strategies within each task.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from design_warm import (ARMS, FROZEN, HERE, REPEATS, SOURCE, TASKS, af, alias,
                         key_digest, orders, seed, settings, sha, split_digest)

a = af.a
require = a.require


def table_keys(record, plan):
    """Reconstruct all calls in order, including repeated keys within a campaign."""
    actual = af.underlying(record["variant"])
    if actual in ("full", "late"):
        return []
    rules, target = plan["rules"], plan["target"]
    # Within a single rule, ordered increasing prefix lengths imply increasing n.
    keys = sorted(af.table_args(rules["uniform"], target))
    if record["switched"]:
        spec = rules[actual]
        if actual == "union":
            spec = a.union_rule(spec, [a.decode(x, True) for x in record["scores"]])
        keys.extend(sorted(af.table_args(spec, target)))
    return keys


def check_log(log, keys, resident, reference):
    """Only the exact reference digests are shared. Residency is per task and arm."""
    require(isinstance(log, list) and len(log) == len(keys), "Missing or extra table requests")
    counts = Counter(table_requests=len(keys))
    for entry, key in zip(log, keys, strict=True):
        require(entry["key"] == list(key) and all(type(x) is int for x in entry["key"]),
                "Incorrect or out-of-order table key")
        fresh = key not in resident
        require(entry["new"] is fresh, "Incorrect table hit or miss")
        if key not in reference:
            table = af.search.cutoffs(*key)
            require(len(table) == key[2] + 1, "Incomplete reference table")
            reference[key] = key_digest(table)
        require(entry["digest"] == reference[key], "Cutoff digest mismatch")
        if fresh:
            resident.add(key)
            counts["table_misses"] += 1
            counts["table_entries"] += key[2] + 1
        else:
            counts["table_hits"] += 1
    return counts


def check_record(record, full, task, i, arm, plan, prices, resident, reference):
    require(record["strategy"] == arm, "Wrong strategy")
    store = record["store_ns"]
    require(type(store) is int and
            (store == 0 if arm in ("full", "late") else 0 < store < record["packing_ns"]),
            "Uncharged or invalid store time")
    used = set()
    counts = af.checks(record, full, task, seed(task, i), alias(arm), plan, prices, used)
    keys = table_keys(record, plan)
    require(set(keys) == used, "Unreconciled table requests")
    counts["store_ns"] = store  # Included in packing, never add twice.
    counts.update(check_log(record["table_log"], keys, resident, reference))
    return counts


def contrast(x, y, draws, column):
    """Keep the prior paired ratio calculation, with new blocks and a warm-only CI."""
    def saving(period):
        def cost(v):
            return a.rate(v[period, 0], v[period, column])
        return a.saving(cost(x), cost(y))

    # Draw indices are in [1,20). The original helper computes its point on
    # all rows and percentile endpoints on just the specified draws.
    out = af.contrast(x, y, draws, column)
    out["warm_percent"] = saving(slice(1, None))
    out["halves"] = [saving(s) for s in (slice(10), slice(10, None))]
    return out


def arm_report(series):
    require(len(series) == REPEATS, "Incomplete campaigns")
    total = sum(series, Counter())
    cold, warm = series[0], sum(series[1:], Counter())

    def ms(counts, key="elapsed_ns", outcome="verified"):
        return a.rate(counts[key] / 1e6, counts[outcome])

    def components(counts):
        return {k.removesuffix("_ns"): ms(counts, k) for k in a.COMPONENTS}

    fields = ("verified", "strict", "false_rejects", "first_differences", "disagreements",
              "invalid_hits", "lost", "delayed", "delay_updates", "late_grid_changes",
              "items", "checks", "chunks", "switches", "anchor_hits", "cache_entries",
              "rejections", "elapsed_ns", "store_ns", "table_requests", "table_misses", "table_hits",
              "table_entries")
    return dict(starts=REPEATS * a.STARTS, ms_per_hit=ms(total),
                strict_ms=ms(total, outcome="strict"), ms_components=components(total),
                cold_ms_per_hit=ms(cold), warm_ms_per_hit=ms(warm),
                cold_verified=cold["verified"], warm_verified=warm["verified"],
                cold_ms_components=components(cold), warm_ms_components=components(warm),
                cold_table_misses=cold["table_misses"], warm_table_misses=warm["table_misses"],
                **{k: total[k] for k in fields})


def gates(arms, vs, margin_equal, uniform_equal):
    def won(c):
        return (c["percent"] is not None and c["percent"] >= 3
                and c["ci975"][0] is not None and c["ci975"][0] > 0)

    same = margin_equal and uniform_equal
    clean = (all(not r["disagreements"] for r in arms.values())
             and all(not arms[k]["first_differences"] for k in ("margin", "uniform")))
    method = (same and clean and arms["full"]["verified"] >= 120
              and won(vs["full"]) and won(vs["uniform"]))
    strongest = method and all(won(vs[k]) for k in ARMS if k not in ("margin", "legacy"))
    return dict(equivalent=same, margin_equal=margin_equal, uniform_equal=uniform_equal,
                method=method, strongest=strongest)


def summarize(records, task, margin_equal, uniform_equal):
    require(set(records) == set(ARMS), "Missing arm")
    arms = {key: arm_report(v) for key, v in records.items()}
    arrays = {key: np.array([(c["elapsed_ns"], c["verified"], c["strict"]) for c in series])
              for key, series in records.items()}
    rng = np.random.default_rng(173001 + TASKS.index(task))
    draws = rng.integers(1, REPEATS, size=(20_000, REPEATS - 1))

    def compare(x, y):
        return dict(**contrast(arrays[x], arrays[y], draws, 1),
                    strict=contrast(arrays[x], arrays[y], draws, 2))

    vs = {k: compare("margin", k) for k in ARMS if k != "margin"}
    return dict(arms=arms, primary_vs=vs, uniform_vs_python=compare("uniform", "python_uniform"),
                **gates(arms, vs, margin_equal, uniform_equal))


def receipts(folder, meta):
    final = a.read(folder / "complete.json")
    expected = {f"{i:02d}-{t}-{arm}.json.gz"
                for i in range(REPEATS) for t in TASKS for arm in ARMS}
    require(set(final["files"]) == expected | {"session.json"}, "Receipt inventory")
    require({p.name for p in folder.glob("*.json.gz")} == expected, "Unexpected raw records")
    for name, digest in final["files"].items():
        require(sha(folder / name) == digest, "Changed evidence " + name)
    session = a.read(folder / "session.json")
    require(isinstance(session["library"], str) and len(session["library"]) == 64
            and all(c in "0123456789abcdef" for c in session["library"]), "Bad library digest")
    require(session["sources"] == {n: sha(HERE.parent / n) for n in SOURCE}, "Source drift")
    require(session["signature"] == meta["signature"] and session["freeze"] == FROZEN,
            "Freeze mismatch")
    require(session["split"] == {t: split_digest(t) for t in TASKS}, "Wrong panel allocation")
    require(meta["utc"] <= session["utc"] <= final["utc"], "Unexpected phase order")
    return session, final


def analyze(folder):
    meta = settings()
    session, final = receipts(folder, meta)
    a.verify(a.DEV, meta, {t + ".json.gz" for t in TASKS})
    prices = {t: a.development(t, meta["tasks"][t]) for t in TASKS}
    records = {t: {k: [] for k in ARMS} for t in TASKS}
    resident = {(t, k): set() for t in TASKS for k in ARMS}
    reference = {}
    rotation = {t: list(orders(t)) for t in TASKS}
    margin_equal = dict.fromkeys(TASKS, True)
    uniform_equal = dict.fromkeys(TASKS, True)
    when = session["utc"]
    for i in range(REPEATS):
        for task in (TASKS if i % 2 == 0 else TASKS[::-1]):
            group = {k: a.compressed(folder / f"{i:02d}-{task}-{k}.json.gz") for k in ARMS}
            margin_equal[task] &= af.transcript(group["margin"]) == af.transcript(group["legacy"])
            uniform_equal[task] &= af.transcript(group["uniform"]) == af.transcript(group["python_uniform"])
            for arm in rotation[task][i]:
                record = group[arm]
                require(when <= record["utc"] <= final["utc"], "Unexpected trial order")
                when = record["utc"]
                counts = check_record(record, group["full"], task, i, arm, meta["tasks"][task],
                                      prices[task], resident[task, arm], reference)
                records[task][arm].append(counts)
    tasks = {t: summarize(records[t], t, margin_equal[t], uniform_equal[t]) for t in TASKS}
    totals = {k: sum(x["arms"][arm][k] for x in tasks.values() for arm in ARMS)
              for k in ("table_entries", "table_misses", "table_hits", "table_requests")}
    require(totals["table_entries"] == sum(k[2] + 1 for s in resident.values() for k in s)
            and totals["table_misses"] == sum(len(s) for s in resident.values())
            and totals["table_requests"] == totals["table_hits"] + totals["table_misses"],
            "Unreconciled cache totals")
    return dict(tasks=tasks, split=session["split"], distinct_tables=len(reference),
                entries=sum(k[2] + 1 for k in reference), **totals,
                **{k + "_both": all(x[k] for x in tasks.values())
                   for k in ("equivalent", "margin_equal", "uniform_equal", "method", "strongest")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HERE / "results")
    args = parser.parse_args()
    print(json.dumps(analyze(args.folder), sort_keys=True, indent=2, allow_nan=False))
