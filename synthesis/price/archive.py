"""Replay of closed records. `python -B archive.py REPOSITORY_ROOT` reads
<study>/results/ and prints tables. Optional second argument: fresh JSON output path.
Retrospective: recorded counts and times only, nothing is trained."""
import json
import sys
from pathlib import Path

import numpy as np

from price import hypergeom, lower_tail_power

N, ALPHA = 6000, 0.01
LOOKS = list(range(512, 5633, 512))
BARS = {"noisy100": 486, "tiny200": 117}
STUDIES = [("late", "twin"), ("syncstudy", "fast"), ("readcost", "full"),
           ("replicate", "full"), ("plaincheck", "packed")]
MODELS = ("plain", "residual")


def read(root, study, name="attempts.jsonl"):
    path = Path(root) / study / "results" / name
    return [json.loads(line) for line in path.read_text().splitlines()]


def runs(root, study, arm, task, model):
    keep = [r for r in read(root, study)
            if r["task"] == task and r["arm"] == arm and r.get("model", "plain") == model]
    return sorted(keep, key=lambda r: r["seed"])

# ---------------------------------------------------------------- certificate

class Screens:
    """Lagrangian backward recursion over every adaptive screen of one panel.

    u_n(x) = max(g_n P_fail(n,x) - lam P_T(n,x),  0,  max_{m>n} B_nm u_m - price P_all(n,x))
    with B_nm(x,y) = P(x ones among the first n | y among the first m). P_fail and P_all are over
    the recorded checks (P_fail sums only counts below T), so passing checks pay for looks too.
    sum_x u_n - price + lam alpha bounds the net saving of screens whose first look is n."""

    def __init__(self, total, T, counts, looks, alpha):
        counts = np.asarray(counts)
        self.alpha, self.looks = alpha, looks
        x = np.arange(T + 1)
        K, c = np.unique(counts, return_counts=True)
        self.null, self.fail, self.all, self.move, kept = {}, {}, {}, {}, {}
        for n in looks:
            pmf = hypergeom(total, K[:, None], n, x[None, :]) * (c / c.sum())[:, None]
            null, everything = hypergeom(total, T, n, x), pmf.sum(0)
            # drop counts no law reaches with probability 1e-18 (error far below the 1e-12 margin)
            kept[n] = x[null + everything > 1e-18]
            self.null[n], self.all[n] = null[kept[n]], everything[kept[n]]
            self.fail[n] = pmf[K < T].sum(0)[kept[n]]
        for n in looks:
            for m in looks:
                if m > n:
                    self.move[n, m] = hypergeom(m, kept[m][None, :], n, kept[n][:, None])

    def bounds(self, g, price, lam):
        """Upper bounds on the net saving: one row per first look, one column per multiplier."""
        u, out = {}, []
        for n in reversed(self.looks):
            stop = g[n] * self.fail[n][:, None] - np.outer(self.null[n], lam)
            v = np.maximum(stop, 0)
            for m in self.looks:
                if m > n:
                    np.maximum(v, self.move[n, m] @ u[m] - price * self.all[n][:, None], out=v)
            u[n] = v
            out.append(v.sum(0) - price + lam * self.alpha)
        return np.array(out[::-1])

    def unprofitable(self, g, price, random_first, at):
        """True only if explicit multipliers make the bound negative (a certificate).
        random_first: one multiplier for all first looks, else one per first look. Each row of
        bounds is convex in lam, so it is minimised by shrinking a bracket. `at` carries the
        last minimisers to warm-start the next price."""
        def rows(lam):
            h = self.bounds(g, price, lam)
            return h.max(0)[None] if random_first else h

        count = 1 if random_first else len(self.looks)
        lo = [at[i] / 1.2 if at else 1e-4 for i in range(count)]
        hi = [at[i] * 1.2 if at else 1e4 for i in range(count)]
        best, point, todo = np.full(count, np.inf), np.ones(count), list(range(count))
        while todo:
            grid = [np.geomspace(lo[i], hi[i], 6) for i in todo]
            h = rows(np.concatenate(grid))
            for k, i in enumerate(todo):
                row, lam = h[i, 6 * k:6 * k + 6], grid[k]
                j = int(row.argmin())
                if row[j] < best[i]:
                    best[i], point[i] = row[j], lam[j]
                lo[i] = lam[j - 1] if j else lam[0] / 4
                hi[i] = lam[j + 1] if j < 5 else lam[5] * 4
            done = [i for i in todo if best[i] < -1e-12]
            stuck = [i for i in todo if best[i] >= -1e-12
                     and (hi[i] / lo[i] < 1.001 or hi[i] < 1e-8)]
            if stuck:                                   # some first look still pays
                at[:] = point
                return False
            todo = [i for i in todo if i not in done]
        at[:] = point
        return True

    def critical_price(self, g, floor, random_first, tolerance=1e-4):
        """Numerical upper estimate of the critical price, bisected to the relative tolerance."""
        at = []
        high = floor * (1 + tolerance)
        if self.unprofitable(g, high, random_first, at):
            return high
        low, high = high, 1.5 * floor
        while not self.unprofitable(g, high, random_first, at):
            low, high = high, 2 * high
        while high - low > tolerance * floor:
            mid = (low + high) / 2
            if self.unprofitable(g, mid, random_first, at):
                high = mid
            else:
                low = mid
        return high

# ---------------------------------------------------------------- replay tables

def single_looks(counts, T):
    """Best level-alpha power of each single look against the recorded failing counts."""
    counts = np.asarray(counts)
    fail = counts[counts < T]
    x = np.arange(T + 1)
    out = {}
    for n in LOOKS:
        alt = hypergeom(N, fail[:, None], n, x[None, :]).mean(0)
        out[n] = lower_tail_power(hypergeom(N, T, n, x), alt, ALPHA)
    return out


def screen_row(study, task, model, records):
    T = BARS[task]
    counts = np.array([c["count"] for r in records for c in r["checks"]])
    fail = counts[counts < T]
    phi = len(fail) / len(counts)
    D = (T - fail) / np.sqrt(T * (1 - T / N))
    power = single_looks(counts, T)
    linear = {n: 1 - n / N for n in LOOKS}
    G = max(linear[n] * power[n] for n in LOOKS)
    mean = int(round(float(fail.mean())))
    at_mean = max(linear[n] * p for n, p in single_looks([mean], T).items())
    tied = dict(zip(LOOKS, np.minimum.accumulate([1 / power[n] for n in LOOKS])))
    model_of = Screens(N, T, counts, LOOKS, ALPHA)
    row = dict(study=study, task=task, model=model, starts=len(records), checks=len(counts),
               phi=phi, D_mean=float(D.mean()), D_median=float(np.median(D)), G=G,
               phi_G=phi * G, phi_G_at_mean_count=phi * at_mean)
    for name, g in (("linear", linear), ("tied", tied)):
        floor = phi * max(g[n] * power[n] for n in LOOKS)
        for coin, label in ((True, "random"), (False, "fixed")):
            price = model_of.critical_price(g, floor, coin)
            if not coin:        # a random-first certificate also covers a fixed first look
                price = min(price, row[f"{name}_random_price"])
            row[f"{name}_{label}_price"] = price
            row[f"{name}_{label}_ratio"] = price / floor
    return row


def late_start(root):
    """Start screening at a step chosen on an earlier session, evaluated on a later one. A first
    hit before the new first check has no observed continuation: best case it is still there,
    worst case it never returns and trains to the budget."""
    rows = []
    for task, model, later, arms in (
            ("noisy100", "residual", "replicate", ("joint", "pair", "fixed")),
            ("tiny200", "residual", "replicate", ("joint", "pair", "fixed")),
            ("noisy100", "plain", "plaincheck", ("fixed", "history", "fresh")),
            ("tiny200", "plain", "plaincheck", ("fixed", "history", "fresh"))):
        earlier = runs(root, "readcost", "full", task, model)
        records = runs(root, later, dict(STUDIES)[later], task, model)
        hit = [r["checks"][-1]["step"] for r in earlier if r["solved"]]
        first = min(r["checks"][0]["step"] for r in records)
        budget = max(r["checks"][-1]["step"] for r in records)
        total = sum(r["wall_ns"] for r in records) / 1e6
        hits = sum(r["solved"] for r in records)
        full = total / hits
        screens = {}
        for arm in arms:
            other = runs(root, later, arm, task, model)
            cost = sum(r["wall_ns"] for r in other) / 1e6 / sum(r["solved"] for r in other)
            screens[arm] = 100 * (1 - cost / full)
        if model == "residual":
            clocks = ((57.0, 3.4), (57.0, 4.0), (70.0, 2.8))
        else:                                   # update time fitted to the full arm
            checks = np.array([len(r["checks"]) for r in records])
            wall = np.array([r["wall_ns"] / 1e6 for r in records])
            slope = np.polyfit(checks, wall, 1)[0]
            clocks = tuple((F, max((slope - F) / 10, 0)) for F in (45.0, 40.0))
        for check_ms, update_ms in clocks:
            options = []
            for start in range(first, budget + 1, 10):
                saved = extra = worst_extra = lost = 0
                for r in records:
                    steps = [c["step"] for c in r["checks"]]
                    saved += sum(s < start for s in steps) * check_ms
                    if r["solved"] and steps[-1] < start:
                        lost += 1
                        extra += (start - steps[-1]) * update_ms + check_ms
                        worst_extra += ((budget - steps[-1]) * update_ms
                                        + ((budget - start) // 10 + 1) * check_ms)
                best = (total - saved + extra) / hits
                worst = ((total - saved + worst_extra) / (hits - lost)
                         if hits > lost else np.inf)
                options.append(dict(start=start, moved=lost, best=100 * (1 - best / full),
                                    worst=100 * (1 - worst / full)))
            chosen = next(o for o in options if o["start"] == max(min(hit), first))
            rows.append(dict(
                task=task, model=model, check_ms=check_ms, update_ms=update_ms,
                screen_saving=screens, chosen_beforehand=chosen,
                hindsight_no_loss=[o for o in options if o["moved"] == 0][-1],
                hindsight_instant_recovery=max(options, key=lambda o: o["best"])))
    return rows


def persistence_row(name, paths, rng):
    """paths: pass/fail on a common grid. Chance a first hit still passes `lag` checks later."""
    hit = [np.array(p, bool) for p in paths]
    hit = [(a, int(a.argmax())) for a in hit if a.any()]
    lags = {}
    for lag in (1, 2, 4, 8):
        v = [bool(a[h + lag]) for a, h in hit if h + lag < len(a)]
        if len(v) >= 5:
            boot = [np.mean(rng.choice(v, len(v))) for _ in range(2000)]
            lags[lag] = [float(np.mean(v)), float(np.quantile(boot, 0.025)),
                         float(np.quantile(boot, 0.975)), len(v)]
    first = [h for _, h in hit]
    late = {s: float(np.mean([a[s:].any() for a, _ in hit]))
            for s in sorted({int(np.quantile(first, q)) for q in (0, .25, .5, .75, 1)})}
    return dict(name=name, hit=len(hit), runs=len(paths),
                passing_at_end=float(np.mean([a[-1] for a, _ in hit])), lags=lags,
                late_start_keeps=late)


def persistence(root):
    rng = np.random.default_rng(20261230)
    rows = []
    shadow = read(root, "pace", "shadow.jsonl")
    for task in ("letter", "isolet"):
        paths = [[c >= r["target"] for _, c in r["checks"]] for r in shadow if r["task"] == task]
        rows.append(persistence_row(f"shadow {task}", paths, rng))
    crossings = read(root, "crossings", "paths.jsonl")
    for task in ("cifar10", "cifar100"):
        for model in MODELS:
            group = [r for r in crossings if r["task"] == task and r["model"] == model]
            counts = np.array([r["a_hits"] for r in group], float)
            for q in (0.25, 0.5):               # bars from final counts, for description only
                bar = np.quantile(counts[:, -1], q) * 0.9
                rows.append(persistence_row(f"crossings {task} {model} bar {bar:.0f}",
                                            [c >= bar for c in counts], rng))
    return rows

# ---------------------------------------------------------------- main

def main(root, output=None):
    screens = []
    print("study      task     model    starts checks   phi  D mean/med      G  phi*G (mean K)"
          " | price/phi*G floating estimates: linear fixed,random ; tied fixed,random")
    for study, arm in STUDIES:
        for task in BARS:
            for model in MODELS:
                records = runs(root, study, arm, task, model)
                if not records:
                    continue
                r = screen_row(study, task, model, records)
                screens.append(r)
                print(f"{study:10s} {task:8s} {model:8s} {r['starts']:4d} {r['checks']:6d} "
                      f"{r['phi']:.3f} {r['D_mean']:5.2f}/{r['D_median']:5.2f} {r['G']:.4f} "
                      f"{r['phi_G']:.4f} ({r['phi_G_at_mean_count']:.4f}) | "
                      f"{r['linear_fixed_ratio']:.4f} {r['linear_random_ratio']:.4f} ; "
                      f"{r['tied_fixed_ratio']:.4f} {r['tied_random_ratio']:.4f}", flush=True)
    late = late_start(root)
    print("\nLate start, percent saved per hit: chosen beforehand [worst, best], moved hits |"
          " hindsight no-loss | hindsight best if hits recover at once | screens")
    for r in late:
        c, n, i = (r[k] for k in ("chosen_beforehand", "hindsight_no_loss",
                                  "hindsight_instant_recovery"))
        arms = " ".join(f"{a} {v:.1f}" for a, v in r["screen_saving"].items())
        print(f"{r['task']:8s} {r['model']:8s} check {r['check_ms']:.0f} update "
              f"{r['update_ms']:.2f} ms: [{c['worst']:.2f}, {c['best']:.2f}] {c['moved']:2d} | "
              f"{n['start']} {n['best']:.2f} | {i['start']} {i['best']:.2f} {i['moved']} | {arms}")
    persist = persistence(root)
    print("\nPersistence of a first hit: share passing lag checks later [95% bootstrap] n")
    for r in persist:
        lags = "; ".join(f"{k}: {v[0]:.3f} [{v[1]:.2f},{v[2]:.2f}] {v[3]}"
                         for k, v in r["lags"].items())
        keeps = " ".join(f"{s}:{v:.3f}" for s, v in r["late_start_keeps"].items())
        print(f"{r['name']}: hit {r['hit']}/{r['runs']}, at end {r['passing_at_end']:.3f}; "
              f"{lags}\n    late start keeps {keeps}")
    out = dict(screens=screens, late_start=late, persistence=persist)
    if output is not None:
        with Path(output).open("x", encoding="utf-8") as stream:
            json.dump(out, stream, indent=1, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
