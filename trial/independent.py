"""Read-only review after collection. Run python -B trial/independent.py trial/results"""

import json
import sys
from fractions import Fraction as F
from math import isclose
from pathlib import Path

ARMS = ["dense", "twin", "multi", "one", "reuse", "pair", "period", "tail"]
CELLS = [(d, m) for d in ("cifar10", "cifar100") for m in ("plain", "residual")]
# Initial PCG64 (state, inc) from numpy.random.PCG64(92873 + cell).state["state"].
# Fixed constants let this reader replay all 4 x 320,000 draws without NumPy.
STATES = (
    (319492434030381812999328938597109091842, 51763492183770726473965065787245541315),
    (140642862035393607310299610871012750678, 158605760329453977700015175509726342733),
    (322263431191400717576427801087133648037, 148603917166827681080773866393904468191),
    (15796442310050435700311508469590127838, 245312505975559230451217383260338255293),
)


def verify(actual, expected, key):
    if isinstance(expected, F):
        if type(actual) in (int, float) and isclose(
            actual, float(expected), rel_tol=2e-15, abs_tol=2e-13
        ):
            return
    elif actual == expected and type(actual) is type(expected):
        return
    raise ValueError(f"{key} disagrees: summary {actual}, computed {expected}")


def draws(cell):
    state, increment = STATES[cell]
    for _ in range(160_000):
        state = (state * 47026247687942121848144207491837523525 + increment) % (1 << 128)
        shift = state >> 122
        x = (state ^ (state >> 64)) % (1 << 64)
        out = ((x >> shift) | (x << (64 - shift))) % (1 << 64)
        yield (out >> 28) & 15
        yield out >> 60


def savings(candidate, ref):
    a, b = candidate
    c, d = ref
    return 100 * (1 - F(a * d, c * b)) if b and d else None


def bootstrap(groups, cell):
    rows = [
        (
            g["multi"]["wall_ns"],
            g["multi"]["solved"],
            g["dense"]["wall_ns"] + g["twin"]["wall_ns"],
            g["dense"]["solved"] + g["twin"]["solved"],
        )
        for g in groups
    ]
    outcomes = []
    for sample in zip(*[iter(draws(cell))] * 16, strict=True):
        a, b, c, d = map(sum, zip(*(rows[i] for i in sample)))
        x = savings((a, b), (c, d))
        if x is not None:
            outcomes.append(x)
    invalid = 20_000 - len(outcomes)
    outcomes.sort()
    return [None if j <= invalid else outcomes[j - invalid - 1] for j in (125, 19875)] + [invalid]


def fmt(v):
    return "undefined" if v is None else f"{float(v):+.6f}%"


def report(groups, cell=None, index=None):
    totals = {}
    print("\n" + (" ".join(CELLS[index]) if cell else "All starts, descriptive pooling"))
    print(
        "arm    paid_ns  hits  ms/hit  updates  Δupdates  multi_savings  matched_stops  matched_outcomes  faster_later/common_hits"
    )
    for k in ["multi", *[x for x in ARMS if x != "multi"]]:
        rows = [g[k] for g in groups]
        pairs = [(g[k], g["multi"]) for g in groups]
        wall, hits, updates = (sum(r[f] for r in rows) for f in ("wall_ns", "solved", "stop"))
        totals[k] = wall, hits
        if k == "multi":
            base_updates = updates
        unit = F(wall, 10**6 * hits) if hits else None
        saved = savings(totals["multi"], totals[k])
        common = [(a, b) for a, b in pairs if a["solved"] and b["solved"]]
        later = [(a, b) for a, b in common if a["stop"] > b["stop"]]
        same = [
            (a, b) for a, b in pairs if all(a[f] == b[f] for f in ("solved", "stop", "secondary"))
        ]
        stops = sum(a["stop"] == b["stop"] for a, b in pairs)
        faster = sum(a["wall_ns"] < b["wall_ns"] for a, b in later)
        print(
            k,
            wall,
            hits,
            f"{float(unit):.4f}" if unit else "undefined",
            updates,
            f"{updates - base_updates:+d}",
            fmt(saved),
            stops,
            len(same),
            f"{faster}/{len(common)} (later {len(later)})",
        )
        if k == "one":
            for label, subset in [
                ("raw", pairs),
                ("matched", same),
                ("matched hits", [p for p in same if p[0]["solved"]]),
            ]:
                wins = sum(a["wall_ns"] < b["wall_ns"] for a, b in subset)
                ties = sum(a["wall_ns"] == b["wall_ns"] for a, b in subset)
                print(f"  one faster than multi, {label}: {wins}/{len(subset)}, ties {ties}")
        if not cell:
            continue
        stats = cell["arms"][k]
        for key, val in {
            "wall_ms": F(wall, 10**6),
            "solves": hits,
            "updates": updates,
            "ms_per_solve": unit,
            "images": sum(r["images"] for r in rows),
            "checks": sum(len(r["checks"]) for r in rows),
            "validation_ms": F(sum(r["validation_ns"] for r in rows), 10**6),
            "setup_ms": F(sum(r["setup_ns"] for r in rows), 10**6),
        }.items():
            verify(stats[key], val, f"{k}.{key}")
        if k != "multi":
            comp = cell["comparisons"][k]
            verify(comp["savings_pct"], saved, k)
            for key, val in {
                "stop_changed": len(rows) - stops,
                "common": len(common),
                "lost": hits - len(common),
                "gained": totals["multi"][1] - len(common),
                "earlier": len(later),
                "delayed": sum(a["stop"] < b["stop"] for a, b in common),
                "same_stop_secondary_changed": sum(
                    a["stop"] == b["stop"] and a["secondary"] != b["secondary"] for a, b in pairs
                ),
            }.items():
                verify(comp["paired"][key], val, f"{k}.{key}")
    dense, twin = totals["dense"][0], totals["twin"][0]
    avg = tuple(map(sum, zip(totals["dense"], totals["twin"])))
    saved = savings(totals["multi"], avg)
    noise = F(100 * (dense - twin), twin)
    print("multi savings vs dense mean", fmt(saved), "dense over twin", fmt(noise))
    if not cell:
        return
    verify(cell["noise"]["dense_over_twin_pct"], noise, "control drift")
    primary = cell["comparisons"]["average"]
    verify(primary["savings_pct"], saved, "primary savings")
    verify(
        primary["reference_ms_per_solve"],
        F(avg[0], 10**6 * avg[1]) if avg[1] else None,
        "primary reference",
    )
    verify(cell["bootstrap_seed"], 92873 + index, "seed")
    low, high, invalid = bootstrap(groups, index)
    for key, val in zip(("lower_pct", "upper_pct", "invalid"), (low, high, invalid)):
        verify(primary["bootstrap"][key], val, key)
    matched = all(
        g["multi"][f] == g["dense"][f] == g["twin"][f]
        for f in ("solved", "stop", "secondary")
        for g in groups
    )
    gate = {
        "at_least_five_pct": saved is not None and saved >= 5,
        "positive_lower": low is not None and low > 0,
        "identical_stops_and_secondary": matched,
        "timing_control": abs(noise) <= 10,
    }
    verify(cell["gate"], gate, "gate")
    verify(cell["passed"], all(gate.values()), "cell decision")
    print("paired interval", fmt(low), fmt(high), "invalid draws", invalid, gate)
    return all(gate.values())


def main(path):
    if not path.is_dir() and not (
        path.is_file() and path.name in ("attempts.jsonl", "analysis.json")
    ):
        raise ValueError("Expected a results directory, attempts.jsonl or analysis.json")
    folder = path if path.is_dir() else path.parent
    summary = json.loads((folder / "analysis.json").read_bytes())
    raw = (folder / "attempts.jsonl").read_bytes()
    records = {}
    for line in raw.splitlines():
        r = json.loads(line)
        key = r["task"], r["model"], r["seed"], r["arm"]
        if key in records or (not r["solved"] and r["stop"] != 160) or r["wall_ns"] <= 0:
            raise ValueError(f"Invalid or duplicate record {key}")
        records[key] = r
    verify(len(records), 512, "records")
    verify(summary["draws"], 20000, "draws")
    all_groups, passed = [], []
    print(
        "Every failure charged. Δupdates = arm minus multi. Matched outcomes require equal stop, hit flag and secondary count."
    )
    print(
        "Raw wins count shorter wall time even on failures. Faster-later counts shorter wall despite more updates on common hits."
    )
    for i, ((task, model), cell) in enumerate(zip(CELLS, summary["cells"], strict=True)):
        seeds = [196000 + 1000 * i + j for j in range(16)]
        verify((cell["task"], cell["model"], cell["seeds"]), (task, model, seeds), "roster")
        groups = [{a: records[task, model, seed, a] for a in ARMS} for seed in seeds]
        all_groups.extend(groups)
        passed.append(report(groups, cell, i))
    report(all_groups)
    seconds = {a: sum(g[a]["update_ns"] for g in all_groups) / 1e9
               for a in ("multi", "dense", "twin")}
    dense = (seconds["dense"] + seconds["twin"]) / 2
    print(f"Pooled update times in seconds. Multi {seconds['multi']:.2f}, dense mean {dense:.2f}")
    integrity = not summary["integrity"]["conflicts"]
    verify(summary["integrity"]["passed"], integrity, "reported integrity")
    verify(summary["passed"], all(passed), "joint timing gate")
    verify(summary["overall"], all(passed) and integrity, "overall")
    print(
        "Verified totals and gates. Overall",
        summary["overall"],
        "using reported integrity, without a fresh prediction audit.",
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
