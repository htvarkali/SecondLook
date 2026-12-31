"""Bound a late start's time per verified hit on the archived residual replication.

Standard library only. Reads recorded rows. Nothing is trained or timed.
"""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROWS = ROOT / "replicate/results/attempts.jsonl"
TASKS = ("noisy100", "tiny200")
HORIZON, STEP = 240, 10
SKIPS = range(1, 7)
SCREENS = ("fixed", "adaptive", "joint", "pair", "flexible")
# Cost terms: images not scored, extra host reads (negative), one-off setup (negative).
MODELS = {"images": (0,), "images, reads": (0, 1), "images, reads, setup": (0, 1, 2)}


def load(task, path=ROWS):
    """Pair the full and two-look arms by seed and check what the bounds rely on."""
    arms = {"full": {}, "pair": {}}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["task"] == task and row["arm"] in arms:
            if row["seed"] in arms[row["arm"]]:
                raise ValueError("Repeated start")
            arms[row["arm"]][row["seed"]] = row
    full, pair = arms["full"], arms["pair"]
    if len(full) != 36 or full.keys() != pair.keys():
        raise ValueError("Expected 36 paired starts")
    first = next(iter(full.values()))["checks"][0]["step"]
    grid = list(range(first, HORIZON + 1, STEP))
    starts = []
    for seed, row in sorted(full.items()):
        checks, other = row["checks"], pair[seed]
        if [c["step"] for c in checks] != grid[: len(checks)]:
            raise ValueError("Checks must follow one grid")
        if any(c["images"] != 6000 for c in checks):
            raise ValueError("Reference checks must score the whole panel")
        if not row["solved"] and len(checks) != len(grid):
            raise ValueError("A failed start must reach the horizon")
        if (row["solved"], row["stop"]) != (other["solved"], other["stop"]):
            raise ValueError("The two-look rule changed an outcome")
        starts.append((len(checks), row["solved"], row["wall_ns"] / 1e6, other["wall_ns"] / 1e6))
    return starts, len(grid)


def contrasts(task, path=ROWS):
    """One row per screened run: its seed, arm, cost terms and time saved in ms."""
    runs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["task"] == task:
            runs[row["seed"], row["arm"]] = row
    out = []
    for seed in sorted({s for s, _ in runs}):
        full = runs[seed, "full"]
        steps = [c["step"] for c in full["checks"]]
        for arm in SCREENS:
            row = runs[seed, arm]
            if [c["step"] for c in row["checks"]] != steps:
                raise ValueError("Arms must check at the same updates")
            unscored = sum(6000 - c["images"] for c in row["checks"])
            extra = sum(len(c["stages"]) - 1 for c in row["checks"])
            saved = (full["wall_ns"] - row["wall_ns"]) / 1e6
            out.append((seed, arm, (unscored, -extra, -1), saved))
    return out


def solve(matrix, vector):
    """Gaussian elimination with partial pivoting."""
    a = [row + [v] for row, v in zip(matrix, vector)]
    n = len(a)
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(a[r][i]))
        a[i], a[p] = a[p], a[i]
        for r in range(n):
            if r != i:
                f = a[r][i] / a[i][i]
                a[r] = [x - f * y for x, y in zip(a[r], a[i])]
    return [a[i][n] / a[i][i] for i in range(n)]


def fit(rows, terms):
    """Least squares without an intercept. Returns a coefficient per chosen term."""
    xs = [([r[2][j] for j in terms], r[3]) for r in rows]
    k = range(len(terms))
    gram = [[sum(x[i] * x[j] for x, _ in xs) for j in k] for i in k]
    return solve(gram, [sum(x[i] * y for x, y in xs) for i in k])


def variable_cost(rows, terms):
    """Modeled cost of scoring a full panel once and reading it, without fixed overhead."""
    coef = dict(zip(terms, fit(rows, terms)))
    return 6000 * coef[0] + coef.get(1, 0.0)


def bootstrap(rows, terms, draws=2000, seed=1):
    """Pointwise 95% range from resampling whole starts."""
    groups = {}
    for row in rows:
        groups.setdefault(row[0], []).append(row)
    keys = sorted(groups)
    rng = random.Random(seed)
    values = sorted(
        variable_cost([r for k in rng.choices(keys, k=len(keys)) for r in groups[k]], terms)
        for _ in range(draws)
    )
    return values[draws // 40 - 1], values[-draws // 40]


def cost_table():
    lines = [
        "| Task | Cost terms | Image and read cost, ms | 95% range over starts |"
        " Leaving out one arm | Fixed overhead needed, ms |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        rows = contrasts(task)
        starts, horizon = load(task)
        price = interval_price(starts)
        skip = max(k for k in SKIPS if extremes(starts, horizon, k)[0] == 0)
        need = price * break_even(starts, price, skip, *extremes(starts, horizon, skip)[1])
        for name, terms in MODELS.items():
            value = variable_cost(rows, terms)
            low, high = bootstrap(rows, terms)
            out = [variable_cost([r for r in rows if r[1] != a], terms) for a in SCREENS]
            lines.append(
                f"| {task} | {name} | {value:.1f} | {low:.1f} to {high:.1f} |"
                f" {min(out):.1f} to {max(out):.1f} | {need - value:.1f} |"
            )
    return "\n".join(lines)


def interval_price(starts):
    """Least-squares wall time per extra check, which includes ten updates."""
    n = [s[0] for s in starts]
    w = [s[2] for s in starts]
    mn, mw = sum(n) / len(n), sum(w) / len(w)
    return sum((a - mn) * (b - mw) for a, b in zip(n, w)) / sum((a - mn) ** 2 for a in n)


def first_update(horizon):
    """Update L of the first full check on a grid with this many checks."""
    return HORIZON - STEP * (horizon - 1)


def line(starts):
    """Unrestricted full-arm fit: offset b and interval price in wall = b + price * checks."""
    price = interval_price(starts)
    return sum(s[2] - price * s[0] for s in starts) / len(starts), price


def share_floor(starts, horizon):
    """Smallest check share on the fitted line with nonnegative startup a = b - (L - 10) t."""
    offset, price = line(starts)
    if offset < 0 or price <= 0:
        raise ValueError("The fitted line allows no nonnegative prices")
    return max(0.0, 1 - STEP * offset / ((first_update(horizon) - STEP) * price))


def rmse(starts, horizon, startup, step, check):
    first = first_update(horizon)
    errors = [s[2] - startup - step * (first + STEP * (s[0] - 1)) - check * s[0] for s in starts]
    return (sum(e * e for e in errors) / len(errors)) ** 0.5


def refit(starts, horizon, check):
    """Startup a >= 0 and update price t >= 0 by least squares with the check price held fixed."""
    u = [first_update(horizon) + STEP * (s[0] - 1) for s in starts]
    y = [s[2] - check * s[0] for s in starts]
    mu, my = sum(u) / len(u), sum(y) / len(y)
    slope = sum((a - mu) * (b - my) for a, b in zip(u, y)) / sum((a - mu) ** 2 for a in u)
    through = sum(a * b for a, b in zip(u, y)) / sum(a * a for a in u)
    options = [(my - slope * mu, slope), (0.0, max(0.0, through)), (max(0.0, my), 0.0)]
    return min(
        (o for o in options if min(o) >= 0),
        key=lambda o: rmse(starts, horizon, *o, check),
    )


def resampled_floor(starts, horizon, check, draws=2000, seed=1):
    """Pointwise 95% ranges of the price floor and of the line's implied startup at `check`."""
    rng = random.Random(seed)
    floors, startups = [], []
    for _ in range(draws):
        sample = rng.choices(starts, k=len(starts))
        offset, price = line(sample)
        lag = first_update(horizon) - STEP
        floors.append(price - STEP * offset / lag)
        startups.append(offset - lag * (price - check) / STEP)
    return [
        (v[draws // 40 - 1], v[-draws // 40]) for v in (sorted(floors), sorted(startups))
    ]


def modelled_check(task):
    """Image and read cost of one full check from the three-term screened-arm model."""
    return variable_cost(contrasts(task), MODELS["images, reads, setup"])


def startup_table():
    lines = [
        "| Task | First check, update | Price floor on the fitted line, ms (95% range) |"
        " Break-even check, ms | Startup the line implies at the modelled check, ms (95% range) |"
        " Full-arm RMSE, unrestricted line, ms | Refit at the modelled check: a, t, RMSE, ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        starts, horizon = load(task)
        offset, price = line(starts)
        check = modelled_check(task)
        first = first_update(horizon)
        skip = max(k for k in SKIPS if extremes(starts, horizon, k)[0] == 0)
        need = price * break_even(starts, price, skip, *extremes(starts, horizon, skip)[1])
        floor, startup = resampled_floor(starts, horizon, check)
        a, t = refit(starts, horizon, check)
        implied = offset - (first - STEP) * (price - check) / STEP
        lines.append(
            f"| {task} | {first} | {price * share_floor(starts, horizon):.2f}"
            f" ({floor[0]:.0f} to {floor[1]:.0f}) | {need:.2f} |"
            f" {implied:.0f} ({startup[0]:.0f} to {startup[1]:.0f}) |"
            f" {rmse(starts, horizon, offset - (first - STEP) * price / STEP, price / STEP, 0):.2f} |"
            f" {a:.0f}, {t:.3f}, {rmse(starts, horizon, a, t, check):.2f} |"
        )
    return "\n".join(lines)


def per_hit(starts, price, skip, check, extra, hits):
    """Modelled seconds per verified hit when `skip` checks of the given price are removed."""
    wall = sum(s[2] for s in starts)
    return (wall + price * extra - check * skip * len(starts)) / hits / 1000


def time_table():
    """Both nonnegative cases, over every continuation of the missed starts."""
    lines = [
        "| Task | Policy | First hits missed | Fitted line held, s per hit |"
        " Refit at the modelled check, s per hit |",
        "|---|---|---:|---:|---:|",
    ]
    for task in TASKS:
        starts, horizon = load(task)
        _, price = line(starts)
        low = price * share_floor(starts, horizon)
        check = modelled_check(task)
        refitted = STEP * refit(starts, horizon, check)[1] + check
        hits = sum(s[1] for s in starts)
        for name, column in (("full", 2), ("two looks, recorded", 3)):
            value = f"{sum(s[column] for s in starts) / hits / 1000:.3f}"
            lines.append(f"| {task} | {name} | 0 | {value} | {value} |")
        for skip in SKIPS:
            missed, best, worst = extremes(starts, horizon, skip)
            held = (
                per_hit(starts, price, skip, price, *best),
                per_hit(starts, price, skip, low, *worst),
            )
            fitted = [per_hit(starts, refitted, skip, check, *x) for x in (best, worst)]
            cells = [" to ".join(f"{v:.3f}" for v in pair) for pair in (held, fitted)]
            lines.append(
                f"| {task} | late, {skip} more skipped | {missed} | {cells[0]} | {cells[1]} |"
            )
    return "\n".join(lines)


def overhead_table():
    """Refit at the modelled check plus a fixed overhead h, at the largest skip with no miss."""
    lines = [
        "| Overhead h, ms | noisy100, 2 more skipped, s per hit | RMSE, ms |"
        " tiny200, 4 more skipped, s per hit | RMSE, ms |",
        "|---:|---:|---:|---:|---:|",
    ]
    data = []
    for task in TASKS:
        starts, horizon = load(task)
        skip = max(k for k in SKIPS if extremes(starts, horizon, k)[0] == 0)
        data.append((starts, horizon, skip, modelled_check(task)))
    for overhead in (0, 10, 20, 25, 30, 40):
        cells = []
        for starts, horizon, skip, check in data:
            price = check + overhead
            fitted = refit(starts, horizon, price)
            time = per_hit(starts, 0.0, skip, price, 0, sum(s[1] for s in starts))
            cells.append(f"{time:.3f} | {rmse(starts, horizon, *fitted, price):.2f}")
        lines.append(f"| {overhead} | {' | '.join(cells)} |")
    return "\n".join(lines)


def extremes(starts, horizon, skip):
    """(extra intervals, verified hits) under the best and worst continuation."""
    if not 0 <= skip < horizon:
        raise ValueError("Impossible skip")
    hits = sum(s[1] for s in starts)
    missed = [n for n, solved, *_ in starts if solved and n <= skip]
    best = (sum(skip + 1 - n for n in missed), hits)
    worst = (sum(horizon - n for n in missed), hits - len(missed))
    return len(missed), best, worst


def saving(starts, price, skip, share, extra, hits):
    """Percent saved in time per hit against full checks."""
    wall = sum(s[2] for s in starts)
    time = wall + price * (extra - share * skip * len(starts))
    full_hits = sum(s[1] for s in starts)
    return 100 * (1 - (time / hits) / (wall / full_hits))


def break_even(starts, price, skip, extra, hits):
    """Smallest check share at which the late start matches the two-look rule."""
    wall = sum(s[2] for s in starts)
    target = sum(s[3] for s in starts) * hits / sum(s[1] for s in starts)
    return (wall + price * extra - target) / (price * skip * len(starts))


def summary(task, scale=1.0):
    starts, horizon = load(task)
    price = scale * interval_price(starts)
    wall = sum(s[2] for s in starts)
    out = {
        "price_ms": price,
        "pair_saving_pct": 100 * (1 - sum(s[3] for s in starts) / wall),
        "rows": [],
    }
    for skip in SKIPS:
        missed, best, worst = extremes(starts, horizon, skip)
        if worst[1] <= 0:
            raise ValueError("No verified hit left")
        out["rows"].append(
            {
                "skip": skip,
                "missed": missed,
                "half": [saving(starts, price, skip, 0.5, *x) for x in (worst, best)],
                "full": [saving(starts, price, skip, 1.0, *x) for x in (worst, best)],
                "share_needed": [break_even(starts, price, skip, *x) for x in (best, worst)],
            }
        )
    return out


def share_text(value):
    return "never" if value > 1 else f"{value:.2f}"


def table():
    lines = [
        "| Task | Checks skipped | First hits missed | Saved, share 0.5 | Saved, share 1 |"
        " Share needed, best recovery | Share needed, no recovery |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task in TASKS:
        for row in summary(task)["rows"]:
            cells = []
            for key in ("half", "full"):
                low, high = (f"{v:.1f}%" for v in row[key])
                cells.append(low if low == high else f"{low} to {high}")
            need = " | ".join(share_text(v) for v in row["share_needed"])
            lines.append(
                f"| {task} | {row['skip']} | {row['missed']} | {cells[0]} | {cells[1]} | {need} |"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    for task in TASKS:
        for scale in (0.75, 1.0, 1.25):
            s = summary(task, scale)
            print(
                f"{task} price x{scale}: {s['price_ms']:.1f} ms, two-look saves"
                f" {s['pair_saving_pct']:.2f}%, share needed",
                [[share_text(v) for v in r["share_needed"]] for r in s["rows"]],
            )
    for task in TASKS:
        for name, terms in MODELS.items():
            coef = dict(zip(terms, fit(contrasts(task), terms)))
            bad = [f"{('read', 'setup')[j - 1]} {coef[j]:.2f} ms" for j in (1, 2) if coef.get(j, 0) < 0]
            if bad:
                print(f"Model warning, {task}, {name}: negative", ", ".join(bad))
    print(table())
    print(cost_table())
    print(startup_table())
    print(time_table())
    print(overhead_table())
