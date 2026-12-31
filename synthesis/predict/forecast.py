"""Forecast timing contrasts from earlier sessions only. See DECLARED.md for the rule.

Standard library only. Reads recorded rows. Nothing is trained or timed.
"""

import csv
from itertools import combinations
import json
from math import sqrt
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
PANEL = 6000
DRAWS, SEED = 4000, 1
TASKS = ("noisy100", "tiny200")
T5 = 2.570582  # 97.5% point of Student t with 5 degrees of freedom


def cell(study, task, model="plain", root=ROOT):
    """{seed: {arm: row}} for one task and network."""
    out = {}
    path = root / study / "results/attempts.jsonl"
    for text in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(text)
        if row["task"] == task and row.get("model", "plain") == model:
            if row["arm"] in out.setdefault(row["seed"], {}):
                raise ValueError("Repeated attempt")
            out[row["seed"]][row["arm"]] = row
    if len({frozenset(v) for v in out.values()}) != 1:
        raise ValueError("Every start needs every arm")
    return out


def counts(row):
    """What a forecast may read from a target row: images not scored, extra reads, checks."""
    checks = row["checks"]
    return (
        sum(PANEL - c["images"] for c in checks),
        sum(len(c["stages"]) - 1 for c in checks),
        len(checks),
    )


def ms(row):
    return row["wall_ns"] / 1e6


def same_stops(starts, arms):
    for arms_of in starts.values():
        if len({(arms_of[a]["stop"], arms_of[a]["solved"]) for a in arms}) != 1:
            raise ValueError("Arms must stop together")


def solve(matrix, vector):
    a = [list(r) + [v] for r, v in zip(matrix, vector)]
    n = len(a)
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(a[r][i]))
        if abs(a[p][i]) < 1e-9:
            return None
        a[i], a[p] = a[p], a[i]
        for r in range(n):
            if r != i:
                f = a[r][i] / a[i][i]
                a[r] = [x - f * y for x, y in zip(a[r], a[i])]
    return [a[i][n] / a[i][i] for i in range(n)]


def nonnegative_fit(xs, ys):
    """Least squares with every coefficient at least zero, by trying every active set."""
    k = len(xs[0])
    gram = [[sum(x[i] * x[j] for x in xs) for j in range(k)] for i in range(k)]
    cross = [sum(x[i] * y for x, y in zip(xs, ys)) for i in range(k)]
    best, value = [0.0] * k, 0.0
    for size in range(1, k + 1):
        for used in combinations(range(k), size):
            got = solve([[gram[i][j] for j in used] for i in used], [cross[i] for i in used])
            if got is None or min(got) < 0:
                continue
            # At a restricted optimum the squared error is y'y minus b'X'y.
            score = -sum(b * cross[i] for b, i in zip(got, used))
            if score < value:
                best = [0.0] * k
                for b, i in zip(got, used):
                    best[i] = b
                value = score
    return best


def source_rows(starts, screens, references):
    """Per start: the reference point (checks, ms) and one (terms, ms saved) row per screen."""
    out = []
    for arms in starts.values():
        base = sum(ms(arms[a]) for a in references) / len(references)
        rows = []
        for arm in screens:
            unscored, reads, _ = counts(arms[arm])
            rows.append(((unscored / 1000, -reads, -1), base - ms(arms[arm])))
        out.append(((counts(arms[references[0]])[2], base), rows))
    return out


def prices(sample):
    """(c per 1,000 images, r, A), then intercept and slope of the reference line, in ms."""
    pairs = [p for _, rows in sample for p in rows]
    c, r, setup = nonnegative_fit([x for x, _ in pairs], [y for _, y in pairs])
    points = [p for p, _ in sample]
    mx = sum(x for x, _ in points) / len(points)
    my = sum(y for _, y in points) / len(points)
    spread = sum((x - mx) ** 2 for x, _ in points)
    slope = sum((x - mx) * (y - my) for x, y in points) / spread if spread else 0.0
    return c, r, setup, my - slope * mx, slope


def twin_noise(task):
    """Relative time differences between two identical arms in the synchronization study."""
    starts = cell("syncstudy", task)
    same_stops(starts, ("fast", "twin"))
    return [
        2 * (ms(a["fast"]) - ms(a["twin"])) / (ms(a["fast"]) + ms(a["twin"]))
        for a in starts.values()
    ]


def modelled(price, target):
    """Percent saved by the cost model for a list of (unscored, reads, checks)."""
    c, r, setup, base, slope = price
    saved = sum(c * u / 1000 - r * x - setup for u, x, _ in target)
    return 100 * saved / sum(base + slope * n for _, _, n in target)


def middle(values, tail=0.025):
    values = sorted(values)
    k = int(tail * len(values))
    return values[k - 1], values[-k]


def forecast(source, target, noise, draws=DRAWS, seed=SEED):
    """Point forecast with the full range, the price-only range and the noise-only range."""
    rng = random.Random(seed)
    point = prices(source)
    total, only_price, only_noise = [], [], []
    for _ in range(draws):
        price = prices(rng.choices(source, k=len(source)))
        clocks = [price[3] + price[4] * n for _, _, n in target]
        shock = sum(w * rng.choice(noise) * rng.choice((-1, 1)) for w in clocks)
        shock *= 100 / sum(clocks)
        value = modelled(price, target)
        total.append(value + shock)
        only_price.append(value)
        only_noise.append(shock)
    return {
        "prices": point,
        "point": modelled(point, target),
        "range": middle(total),
        "price_range": middle(only_price),
        "noise_range": middle(only_noise),
    }


def decide(span, in_domain=True):
    if not in_domain:
        return "abstain"
    return "saves" if span[0] > 0 else "loses" if span[1] < 0 else "abstain"


SYNC = ("syncstudy", "plain", ("one", "pair"), ("fast", "twin"))
READ = ("readcost", "residual", ("fixed", "adaptive", "joint"), ("full",))
# target study, network, screens, reference, source, in domain
PLAN = (
    ("readcost", "plain", ("fixed", "adaptive", "joint"), "full", SYNC, True),
    ("replicate", "residual", ("fixed", "adaptive", "joint", "pair", "flexible"), "full", READ, True),
    ("readcost", "residual", ("fixed", "adaptive", "joint"), "full", SYNC, False),
    ("plaincheck", "plain", ("fixed", "fresh", "history"), "packed", SYNC, False),
)


def cells():
    """Every declared cell, with the forecast computed before its durations are used."""
    out = []
    for study, model, screens, reference, source, known in PLAN:
        name, source_model, source_screens, source_references = source
        for task in TASKS:
            earlier = cell(name, task, source_model)
            same_stops(earlier, source_screens + source_references)
            rows = source_rows(earlier, source_screens, source_references)
            starts = cell(study, task, model)
            same_stops(starts, screens + (reference,))
            for arm in screens:
                target = [counts(a[arm]) for a in starts.values()]
                got = forecast(rows, target, twin_noise(task))
                got.update(study=study, model=model, task=task, arm=arm, starts=len(starts), known=known)
                got["call"] = decide(got["range"], known)
                spent = sum(ms(a[arm]) for a in starts.values())
                got["recorded"] = 100 * (1 - spent / sum(ms(a[reference]) for a in starts.values()))
                out.append(got)
    return out


def span(pair):
    return f"{pair[0]:.1f} to {pair[1]:.1f}"


def table(results):
    lines = [
        "| Target | Task | Screen | Forecast, % | 95% range | From prices | From noise | Call | Recorded, % | In range |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---|",
    ]
    for r in results:
        inside = r["range"][0] <= r["recorded"] <= r["range"][1]
        lines.append(
            f"| {r['study']}, {r['model']} | {r['task']} | {r['arm']} | {r['point']:.1f} | {span(r['range'])} |"
            f" {span(r['price_range'])} | {span(r['noise_range'])} | {r['call']}{'' if r['known'] else ' (domain)'} |"
            f" {r['recorded']:.2f} | {'yes' if inside else 'no'} |"
        )
    return "\n".join(lines)


def pilot_table(folder=ROOT / "synthesis/overlap"):
    """Block scatter of the synthetic pilot against its two-point tolerance."""
    with (folder / "predicted.csv").open(encoding="utf-8") as handle:
        said = {(r["interval"], r["policy"]): float(r["predicted_saving_pct"]) for r in csv.DictReader(handle)}
    blocks = {}
    with (folder / "timed.csv").open(encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            blocks.setdefault((r["interval"], r["policy"]), {})[r["block"]] = float(r["ms"])
    lines = [
        "| Steps per check | Policy | Forecast, % | Recorded, % | Mean block saving, % | 95% half-width | Missed by over 2 | Forecast in block interval |",
        "|---:|---|---:|---:|---:|---:|---|---|",
    ]
    tally = {"missed": 0, "covered misses": 0, "wide": 0}
    for (interval, policy), want in said.items():
        if policy == "full":
            continue
        mine, full = blocks[interval, policy], blocks[interval, "full"]
        recorded = 100 * (1 - sum(mine.values()) / sum(full.values()))
        each = [100 * (1 - mine[b] / full[b]) for b in sorted(full)]
        mean = sum(each) / len(each)
        half = T5 * sqrt(sum((v - mean) ** 2 for v in each) / (len(each) - 1) / len(each))
        missed, covered = abs(recorded - want) > 2, abs(want - mean) <= half
        tally["missed"] += missed
        tally["covered misses"] += missed and covered
        tally["wide"] += half > 2
        lines.append(
            f"| {interval} | {policy} | {want:.2f} | {recorded:.2f} | {mean:.2f} | {half:.2f} |"
            f" {'yes' if missed else 'no'} | {'yes' if covered else 'no'} |"
        )
    return "\n".join(lines), tally


def criteria(results):
    known = [r for r in results if r["known"]]
    decided = [r for r in known if r["call"] != "abstain"]
    wrong = [r for r in decided if (r["recorded"] > 0) != (r["call"] == "saves")]
    outside = {
        study: sum(not r["range"][0] <= r["recorded"] <= r["range"][1] for r in known if r["study"] == study)
        for study in ("readcost", "replicate")
    }
    return {"decided": len(decided), "wrong": len(wrong), "outside": outside,
            "always_saves_wrong": sum(r["recorded"] <= 0 for r in known),
            "passed": bool(decided) and not wrong and max(outside.values()) <= 1}


# Everything from here to the printout was added after the first run. Post hoc.


def carried(results, draws=DRAWS, seed=SEED):
    """Residual cells whose arm was timed before: also take the counts from the source session."""
    lines = [
        "| Task | Screen | Earlier session, % | Forecast with earlier counts, % | 95% range | Recorded, % |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in results:
        if r["study"] != "replicate" or r["arm"] not in READ[2]:
            continue
        starts = cell("readcost", r["task"], "residual")
        rows = source_rows(starts, READ[2], READ[3])
        had = [counts(a[r["arm"]]) for a in starts.values()]
        noise, rng, values = twin_noise(r["task"]), random.Random(seed), []
        for _ in range(draws):
            price = prices(rng.choices(rows, k=len(rows)))
            target = rng.choices(had, k=r["starts"])
            clocks = [price[3] + price[4] * n for _, _, n in target]
            shock = sum(w * rng.choice(noise) * rng.choice((-1, 1)) for w in clocks)
            values.append(modelled(price, target) + 100 * shock / sum(clocks))
        before = 100 * (1 - sum(ms(a[r["arm"]]) for a in starts.values()) / sum(ms(a["full"]) for a in starts.values()))
        lines.append(
            f"| {r['task']} | {r['arm']} | {before:.2f} | {modelled(prices(rows), had):.1f} |"
            f" {span(middle(values))} | {r['recorded']:.2f} |"
        )
    return "\n".join(lines)


def need_table():
    """Images a start must avoid before a screen repays its setup and reads, at source prices."""
    lines = [
        "| Task | Setup, in images | One extra read, in images | Images avoided per start, two looks | Extra reads per start | Images needed per start |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        c, read, setup, *_ = prices(source_rows(cell("readcost", task, "residual"), READ[2], READ[3]))
        starts = cell("replicate", task, "residual")
        had = [counts(a["pair"]) for a in starts.values()]
        images, reads = (sum(h[i] for h in had) / len(had) for i in (0, 1))
        a, b = 1000 * setup / c, 1000 * read / c
        lines.append(f"| {task} | {a:,.0f} | {b:,.0f} | {images:,.0f} | {reads:.2f} | {a + b * reads:,.0f} |")
    return "\n".join(lines)


def slowest(task="noisy100", arm="joint"):
    """Seed, durations and the saving without the pair that moves this contrast most."""
    pairs = {s: (ms(a["full"]), ms(a[arm])) for s, a in cell("readcost", task).items()}
    seed = max(pairs, key=lambda s: abs(pairs[s][1] - pairs[s][0]))
    full, screen = (sum(p[i] for p in pairs.values()) for i in (0, 1))
    f, j = pairs[seed]
    return {"seed": seed, "full": f, "screen": j, "all": 100 * (1 - screen / full),
            "without": 100 * (1 - (screen - j) / (full - f)), "relative": 2 * (j - f) / (j + f)}


def transferred_skip(task):
    """Checks a late start would drop if it began at the earlier session's earliest hit, and hits it misses."""
    def hits(study):
        starts = cell(study, task, "residual").values()
        return [len(a["full"]["checks"]) for a in starts if a["full"]["solved"]]
    skip = min(hits("readcost")) - 1
    later = hits("replicate")
    return skip, sum(n <= skip for n in later), len(later)


if __name__ == "__main__":
    results = cells()
    print(table(results))
    print()
    text, tally = pilot_table()
    print(text)
    print()
    for r in results:
        if r["arm"] == "fixed":
            c, read, setup, base, slope = r["prices"]
            print(f"Source prices for {r['study']}, {r['model']}, {r['task']}: panel {6 * c:.1f} ms,"
                  f" read {read:.2f}, setup {setup:.2f}, line {base:.0f} + {slope:.1f} n")
    print("Criteria", criteria(results))
    print("Pilot", tally)
    print("Post hoc")
    print(carried(results))
    print()
    print(need_table())
    print()
    print("Largest pair", slowest())
    print("Largest twin difference", max(abs(v) for v in twin_noise("noisy100")))
    print("Late start from the earlier session", {t: transferred_skip(t) for t in TASKS})
