"""Synthetic timing test of the critical look price (PROTOCOL.md).

Random weights, random images, replayed check counts from closed studies. No training outcome
is produced.

Order of subcommands:  prices -> predict -> run -> replay -> analyze

    python -B dial.py --project <repo/project> prices
    python -B dial.py --project <repo/project> predict
    python -B dial.py --project <repo/project> run
    python -B dial.py --project <repo/project> replay
    python -B dial.py --project <repo/project> analyze

`--smoke a|b` writes a tiny configuration with SYNTHETIC counts under smoke/<name>/, so that no
real prediction is ever computed by a smoke test. Real outputs go to results/. No output file is
ever overwritten: a failed or partial attempt stays where it is and is logged in log.jsonl.

Output files (all plain text):
  prices.json, prices_drift.json   raw microseconds per repetition
  predictions.json    cell-level numbers, lengths, cutoffs, intervals, seeds, SHA-256 of
                      prices.json, of policies.json and of every policy table
  policies.json       the adaptive policy tables, run-length encoded as [[action, count], ...]
                      per look length (-1 reject, 0 complete, else next length; counts past the
                      end complete). If predictions.json exists, `predict` only rebuilds this
                      file from prices.json and the counts and checks it byte for byte.
  rows_<network>.csv  evaluation, one row per check. Line 1 is "# " + JSON metadata, line 2 the
                      column names:
                        s      count stream
                        h      half (0 or 1)
                        c      check number within the cell
                        K      replayed full count
                        o      order the arms ran in (f full, s single, a adaptive, i imageonly)
                        f_us s_us a_us i_us    integer microseconds of each arm
                        s_p a_p i_p            path of each screen: prefix lengths looked at, in
                               units of 512, joined by ".", F = scored to 6000, suffix r =
                               rejected. The full arm's path is always F.
                        x      prefix counts at 512, 1024, ..., 5632, joined by ";"
  replay_<stream>.csv whole loops, one row per start and arm, same two header lines:
                        seed, arm, pos (place in the start's random order), us (integer
                        microseconds), updates, checks (number performed), miss (screen rejected
                        the archived passing check), assumed (late_prior hit assumed), skipped
                        (checks late_hindsight drops), stop (archived), paths (screen arms only:
                        one path per check, joined by "|")
  log.jsonl           every attempt, failure and half cell, with load averages
  summary.json, summary.txt        analysis
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "2")

import argparse
import hashlib
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import scipy
import torch
from scipy.special import gammaln, logsumexp
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
REJECT, COMPLETE = -1, 0

# ----------------------------------------------------------------------------- fixed settings

PANEL = 6000
STEP = 512
RISK = 0.01
NETWORKS = {
    # channels, residual blocks at the last two widths, device
    "quarter": ((6, 8, 16), False, "mps"),
    "half": ((12, 16, 32), False, "mps"),
    "plain": ((24, 32, 64), False, "mps"),
    "residual": ((24, 32, 64), True, "mps"),
    "wide": ((48, 64, 128), True, "mps"),
    "cpu-quarter": ((6, 8, 16), False, "cpu"),
    "vit": (None, None, "mps"),  # small vision transformer, see class ViT
}
STREAMS = {
    # model used by the source studies, task, outputs, target T
    "plain-noisy100": ("plain", "noisy100", 100, 486),
    "plain-tiny200": ("plain", "tiny200", 200, 117),
    "residual-noisy100": ("residual", "noisy100", 100, 486),
    "residual-tiny200": ("residual", "tiny200", 200, 117),
}
CALIBRATION = {"plain": ("readcost", "full"), "residual": ("readcost", "full")}
EVALUATION = {"plain": ("plaincheck", "packed"), "residual": ("replicate", "full")}
CELL_ARMS = ("full", "single", "adaptive", "imageonly")
REPLAY_ARMS = (
    "full",
    "single",
    "adaptive",
    "late_hindsight",
    "late_prior",
    "late_hindsight_adaptive",
)
SEEDS = dict(
    panel=20261,
    weights=20262,
    training_data=20263,
    price_order=20264,
    drift_order=20265,
    predict_bootstrap=20266,
    checks=20267,
    cell_order=20268,
    arm_order=20269,
    replay_chain=20270,
    replay_order=20271,
    analysis=20272,
    replay_bootstrap=20273,
    synthetic_counts=20274,
)


def config(smoke=None):
    base = dict(
        smoke=smoke,
        networks=list(NETWORKS),
        streams=list(STREAMS),
        price_reps=12,
        drift_reps=4,
        warm_passes=2,
        cpu_threads=4,  # SPEC: cpu-quarter on 4 threads
        mps_host_threads=1,
        predict_boot=2000,
        eval_checks=160,
        analysis_boot=10000,
        train_pool=3200,
        batch=64,
        block=10,
        budget=240,
        replay_starts=36,
    )
    if smoke is None:
        return base
    base.update(
        streams=["plain-noisy100", "residual-tiny200"],
        price_reps=3,
        drift_reps=2,
        cpu_threads=2,
        predict_boot=200,
        eval_checks=6,
        analysis_boot=200,
        replay_starts=2,
        budget=60,
    )
    if smoke == "a":
        base["networks"] = ["plain", "residual"]
    elif smoke == "b":
        base["networks"] = ["quarter", "half", "wide", "cpu-quarter", "vit"]
    else:
        raise ValueError("Unknown smoke set")
    return base


def lengths_for(panel=PANEL, step=STEP):
    return tuple(range(step, panel, step))


def chunk_sizes(panel=PANEL, step=STEP):
    ls = lengths_for(panel, step)
    return tuple(sorted(set(ls) | {panel - n for n in ls} | {panel}))


def chunk_offset(size, panel=PANEL, step=STEP):
    """Offset at which a price chunk is timed: completions sit at the end of the panel."""
    return panel - size if size < panel and (panel - size) % step == 0 else 0


# ----------------------------------------------------------------------------- files and logs


def environment():
    return dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        scipy=scipy.__version__,
        platform=platform.platform(),
        mps_fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK"),
    )


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode(obj):
    def default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
        raise TypeError(type(o))

    return json.dumps(obj, default=default, separators=(",", ":"), allow_nan=False)


def write_new(path, obj):
    with open(path, "x") as f:
        f.write(encode(obj) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_json(path):
    return json.loads(Path(path).read_text())


def scrub(text):
    """Remove anything that looks like an absolute path (may contain a user name)."""
    return re.sub(r"(?:/[^\s'\":]+){2,}", "<path>", str(text))[:500]


def out_dir(cfg):
    return HERE / "results" if cfg["smoke"] is None else HERE / "smoke" / cfg["smoke"]


def log_event(out, **event):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "log.jsonl", "a") as f:
        f.write(encode(dict(utc=utc(), load=list(os.getloadavg()), **event)) + "\n")


# ----------------------------------------------------------------------------- count streams


def load_stream(project, study, model, arm, task):
    """Full-check schedules of one archived arm, one entry per start (the bootstrap cluster)."""
    path = Path(project) / study / "results" / "attempts.jsonl"
    starts = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["arm"] != arm or r["task"] != task or r.get("model", model) != model:
                continue
            if any(c["images"] != PANEL for c in r["checks"]):
                raise ValueError("Expected full checks only")
            starts.append(
                dict(
                    seed=r["seed"],
                    steps=[c["step"] for c in r["checks"]],
                    counts=[c["count"] for c in r["checks"]],
                    stop=r["stop"],
                    solved=bool(r["solved"]),
                )
            )
    if not starts:
        raise ValueError(f"No starts for {study} {model} {arm} {task}")
    return sorted(starts, key=lambda s: s["seed"]), sha256(path)


def synthetic_stream(cfg, stream, kind, target):
    """Invented schedules for smoke tests: counts climb towards the target."""
    rng = np.random.default_rng(
        [SEEDS["synthetic_counts"], list(STREAMS).index(stream), kind == "evaluation"]
    )
    starts = []
    for i in range(6 if kind == "calibration" else cfg["replay_starts"] + 2):
        counts, steps = [], []
        for j, step in enumerate(range(20, cfg["budget"] + 1, 10)):
            k = int(target * (0.5 + 0.15 * j) + rng.integers(-10, 11))
            counts.append(k)
            steps.append(step)
            if k >= target:
                break
        starts.append(
            dict(seed=i, steps=steps, counts=counts, stop=steps[-1], solved=counts[-1] >= target)
        )
    return starts, "synthetic"


def streams_for(cfg, project, stream, kind):
    model, task, _, target = STREAMS[stream]
    if cfg["smoke"] is not None:
        return synthetic_stream(cfg, stream, kind, target)
    study, arm = (CALIBRATION if kind == "calibration" else EVALUATION)[model]
    return load_stream(project, study, model, arm, task)


# ----------------------------------------------------------------------------- exact arithmetic


def logpmf(x, N, K, n):
    """log P(X = x) for x marked images among the first n of N, K marked. Broadcasts."""
    x, N, K, n = np.broadcast_arrays(*(np.asarray(v, dtype=np.int64) for v in (x, N, K, n)))
    ok = (x >= 0) & (x <= K) & (x <= n) & (n - x <= N - K)
    out = np.full(x.shape, -np.inf)
    a, b, c, d = x[ok], N[ok], K[ok], n[ok]

    def choose(p, q):
        return gammaln(p + 1.0) - gammaln(q + 1.0) - gammaln(p - q + 1.0)

    out[ok] = choose(c, a) + choose(b - c, d - a) - choose(b, d)
    return out


def pmfmat(N, n, Ks, X):
    """[len(Ks), X] matrix of P(X_n = x | K)."""
    return np.exp(logpmf(np.arange(X)[None, :], N, np.asarray(Ks)[:, None], n))


class Geometry:
    """Count-independent transition tables for nested prefixes, built lazily."""

    def __init__(self, N, lengths, X):
        self.N, self.lengths, self.X = N, tuple(lengths), int(X)
        self._h, self._b = {}, {}

    def logback(self, n, m):
        """log P(X_n = x | X_m = y) as [x, y]; hypergeometric(m, y, n)."""
        if (n, m) not in self._h:
            x = np.arange(self.X)
            self._h[n, m] = logpmf(x[:, None], m, np.minimum(x, m)[None, :], n)
            self._h[n, m][:, x > m] = -np.inf
        return self._h[n, m]

    def back(self, n, m):
        if (n, m) not in self._b:
            self._b[n, m] = np.exp(self.logback(n, m))
        return self._b[n, m]


class Policy:
    """first look length and a table of actions[i, x] at lengths[i] after x correct.

    REJECT (-1), COMPLETE (0: score the remaining N - n) or the next prefix length.
    Counts beyond the table always complete.
    """

    def __init__(self, first, lengths, actions):
        self.first = int(first)
        self.lengths = tuple(lengths)
        self.actions = np.asarray(actions, dtype=np.int64)

    def action(self, n, x):
        row = self.actions[self.lengths.index(n)]
        return int(row[x]) if x < len(row) else COMPLETE

    def padded(self, n, X):
        row = self.actions[self.lengths.index(n)]
        out = np.full(X, COMPLETE, dtype=np.int64)
        out[: min(X, len(row))] = row[:X]
        return out

    def to_json(self):
        """Run-length rows without trailing completes, so the table width does not matter."""
        rows = []
        for row in self.actions.tolist():
            while row and row[-1] == COMPLETE:
                row.pop()
            runs = []
            for a in row:
                if runs and runs[-1][0] == a:
                    runs[-1][1] += 1
                else:
                    runs.append([a, 1])
            rows.append(runs)
        return dict(first=self.first, lengths=list(self.lengths), rows=rows)

    @classmethod
    def from_json(cls, d):
        rows = [[a for a, k in runs for _ in range(k)] for runs in d["rows"]]
        width = max(1, max(map(len, rows)))
        return cls(d["first"], d["lengths"], [r + [COMPLETE] * (width - len(r)) for r in rows])

    def digest(self):
        return hashlib.sha256(encode(self.to_json()).encode()).hexdigest()

    @classmethod
    def single(cls, n, c, lengths, X):
        actions = np.zeros((len(lengths), X), dtype=np.int64)
        actions[lengths.index(n), : max(c + 1, 0)] = REJECT
        return cls(n, lengths, actions)


def outcomes(policy, geo):
    """All terminal paths of a policy by exact forward recursion.

    f[x] = P(reach this look history | X_n = x) does not depend on K, because given the count in
    a prefix all placements are equally likely. So for any K,
    P(path ends at (n, x)) = f[x] * P(X_n = x | K).
    Returns a list of (chunk sizes, rejected, final look length, f restricted to that ending).
    """
    out = []

    def visit(history, f):
        n = history[-1]
        acts = policy.padded(n, geo.X)
        chunks = tuple(np.diff((0,) + history).tolist())
        for code in np.unique(acts[f > 0]):
            part = np.where(acts == code, f, 0.0)
            if code == REJECT:
                out.append((chunks, True, n, part))
            elif code == COMPLETE:
                out.append((chunks + (geo.N - n,), False, n, part))
            else:
                m = int(code)
                if m <= n or m not in geo.lengths:
                    raise ValueError("Invalid jump")
                visit(history + (m,), geo.back(n, m).T @ part)

    visit((policy.first,), (np.arange(geo.X) <= policy.first).astype(float))
    return out


def path_table(policy, geo, Ks):
    """P[K, path], reject flag per path and the chunk list per path."""
    paths = outcomes(policy, geo)
    P = np.zeros((len(Ks), len(paths)))
    cache = {}
    for j, (_, _, n, f) in enumerate(paths):
        if n not in cache:
            cache[n] = pmfmat(geo.N, n, Ks, geo.X)
        P[:, j] = cache[n] @ f
    if len(Ks) and max(Ks) < geo.X and not np.allclose(P.sum(1), 1, atol=1e-8):
        raise ArithmeticError("Path probabilities do not sum to one")
    return P, np.array([p[1] for p in paths]), [p[0] for p in paths]


def use_matrix(chunks, sizes):
    """[path, size] number of chunks of each size."""
    U = np.zeros((len(chunks), len(sizes)))
    for i, path in enumerate(chunks):
        for m in path:
            U[i, sizes.index(m)] += 1
    return U


_RISK_CACHE = {}


def risk_curve(policy, geo, target):
    """Exact P(reject | K) for every K from target to N."""
    mass = {}
    for _, rejected, n, f in outcomes(policy, geo):
        if rejected:
            mass[n] = mass.get(n, 0) + f
    Ks = np.arange(target, geo.N + 1)
    total = np.zeros(len(Ks))
    X = min(geo.X, target)
    for n, f in mass.items():
        if np.any(f[target:] > 0):
            raise ArithmeticError("Policy rejects a count that already passes")
        key_ = (geo.N, n, target, X)
        if key_ not in _RISK_CACHE:
            _RISK_CACHE[key_] = pmfmat(geo.N, n, Ks, X)
        total += _RISK_CACHE[key_] @ f[:X]
    return total


def risk_at(policy, geo, target):
    return float(
        sum(
            f @ np.exp(logpmf(np.arange(geo.X), geo.N, target, n))
            for _, rejected, n, f in outcomes(policy, geo)
            if rejected
        )
    )


def verify_risk(policy, geo, target, a=RISK):
    worst = float(risk_curve(policy, geo, target).max(initial=0.0))
    if not worst <= a * (1 + 1e-9):
        raise ArithmeticError(f"Risk {worst} exceeds {a}")
    return worst


def cutoffs(N, lengths, target, a=RISK):
    """Largest non-randomised single-look cutoff with P(X_n <= c | K = T) <= a; -1 if none."""
    out = {}
    for n in lengths:
        cdf = np.cumsum(np.exp(logpmf(np.arange(target + 1), N, target, n)))
        out[n] = int((cdf <= a).sum()) - 1
    return out


def mixture_tail(pool, N, n, c):
    """P(X_n > c) under the empirical distribution of counts."""
    Ks, num = np.unique(pool, return_counts=True)
    below = pmfmat(N, n, Ks, c + 1).sum(1) if c >= 0 else np.zeros(len(Ks))
    return float(1 - (num / num.sum()) @ below)


def best_single(pool, N, lengths, target, price, a=RISK):
    """Single look minimising predicted mean time; price maps chunk size to time."""
    cuts = cutoffs(N, lengths, target, a)
    value = {n: price[n] + mixture_tail(pool, N, n, cuts[n]) * price[N - n] for n in lengths}
    n = min(lengths, key=lambda k: (value[k], k))
    return n, cuts[n], value[n]


def image_only(pool, N, lengths, target, a=RISK):
    """Best single look if looks are free and time is proportional to images scored."""
    return best_single(pool, N, lengths, target, {m: float(m) for m in range(N + 1)}, a)[:2]


class Adaptive:
    """Dynamic program on (look length, count) for one calibration pool."""

    def __init__(self, pool, N, lengths, target):
        self.N, self.lengths, self.target = N, tuple(lengths), target
        pool = np.asarray(pool)
        X = max(int(pool.max()), target) + 1
        self.geo = Geometry(N, lengths, X)
        Ks, num = np.unique(pool, return_counts=True)
        logw = np.log(num / num.sum())
        x = np.arange(X)
        self.logmu, self.lognu = {}, {}
        for n in lengths:
            self.logmu[n] = logsumexp(logw[:, None] + logpmf(x[None, :], N, Ks[:, None], n), axis=0)
            self.lognu[n] = logpmf(x, N, target, n)
        # Forward kernel q[x, y] = P(X_m = y | X_n = x) under the calibration mixture.
        self.q = {}
        for i, n in enumerate(lengths):
            known = np.isfinite(self.logmu[n])
            base = np.where(known, self.logmu[n], 0.0)
            for m in lengths[i + 1 :]:
                q = np.exp(self.geo.logback(n, m) + self.logmu[m][None, :] - base[:, None])
                q[~known] = 0
                if not np.allclose(q[known].sum(1), 1, atol=1e-7):
                    raise ArithmeticError("Transition rows do not sum to one")
                self.q[n, m] = q

    def solve(self, price, lam):
        """Minimise E[time] + lam * P_T(reject). Ties prefer completing, then continuing."""
        N, lengths, X = self.N, self.lengths, self.geo.X
        V = {}
        actions = np.zeros((len(lengths), X), dtype=np.int64)
        x = np.arange(X)
        for i in range(len(lengths) - 1, -1, -1):
            n = lengths[i]
            known = np.isfinite(self.logmu[n])
            best = np.full(X, price[N - n], dtype=float)
            act = np.zeros(X, dtype=np.int64)
            for m in lengths[i + 1 :]:
                cand = price[m - n] + self.q[n, m] @ V[m]
                better = known & (cand < best)
                best[better], act[better] = cand[better], m
            # Likelihood ratio P_T / P_calibration: the price of rejecting in this state.
            ratio = self.lognu[n] - np.where(known, self.logmu[n], 0.0)
            cost = lam * np.exp(np.minimum(ratio, 600.0))
            # Rejection is allowed only up to floor(n (T+1) / (N+1)). The constraint in lam is at
            # K = T alone; with passing checks in the calibration pool nu/mu is small at HIGH
            # counts too, and the unrestricted program rejects them, breaking the limit at K > T.
            # For x <= n (K+1) / (N+1), P_K(X_n = x) does not increase from K to K+1, so under
            # this restriction the risk at every K >= T is at most the risk at K = T.
            highest = min(n * (self.target + 1) // (N + 1), self.target - 1)
            better = known & (x <= highest) & (x <= n) & (cost < best)
            best[better], act[better] = cost[better], REJECT
            V[n], actions[i] = best, act
        start = {n: price[n] + float(np.exp(self.logmu[n]) @ V[n]) for n in lengths}
        first = min(lengths, key=lambda n: (start[n], n))
        return Policy(first, lengths, actions), start[first]

    def fit(self, price, a=RISK, iterations=80):
        """Smallest lambda (by bisection) whose deterministic policy has P_T(reject) <= a."""

        def attempt(lam):
            policy = self.solve(price, lam)[0]
            return policy, risk_at(policy, self.geo, self.target)

        policy, risk = attempt(0.0)
        if risk <= a:
            return policy, 0.0, risk
        lo, hi = 0.0, float(price[self.N])
        for _ in range(200):
            policy, risk = attempt(hi)
            if risk <= a:
                break
            lo, hi = hi, hi * 4
        else:
            raise ArithmeticError("No feasible lambda")
        for _ in range(iterations):
            mid = (lo + hi) / 2
            trial, r = attempt(mid)
            if r <= a:
                hi, policy, risk = mid, trial, r
            else:
                lo = mid
            if hi - lo <= 1e-10 * hi:
                break
        return policy, hi, risk


def chain(rng, K, lengths, N):
    """One draw of the prefix counts {length: count} from the exact hypergeometric chain."""
    out, seen, x = {}, 0, 0
    for n in tuple(lengths) + (N,):
        x += int(rng.hypergeometric(K - x, (N - seen) - (K - x), n - seen))
        out[n] = x
        seen = n
    return out


def play(policy, prefix, N, score):
    """Walk one check. score(left, right) does the real work; decisions use replayed counts.

    policy None means a single full chunk. Returns (right endpoints, rejected).
    """
    if policy is None:
        score(0, N)
        return [N], False
    left, n, ends = 0, policy.first, []
    while True:
        score(left, n)
        ends.append(n)
        act = policy.action(n, prefix[n])
        if act == REJECT:
            return ends, True
        if act == COMPLETE:
            score(n, N)
            ends.append(N)
            return ends, False
        left, n = n, act


def chunks_of(ends):
    return [b - a for a, b in zip([0] + list(ends[:-1]), ends)]


def path_cost(ends, price):
    """Additive price model."""
    return sum(price[m] for m in chunks_of(ends))


# ----------------------------------------------------------------------------- device work


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, width, 3, padding=1)
        )

    def forward(self, x):
        return F.relu(x + self.branch(x))


class Block(nn.Module):
    """Pre-norm transformer encoder block."""

    def __init__(self, width, heads, hidden):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, x):
        b, t, w = x.shape
        q, k, v = (
            self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        )
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, w)
        x = x + self.proj(y)
        return x + self.mlp(self.norm2(x))


class ViT(nn.Module):
    """Patch 8 (16 tokens), width 96, 2 blocks, 4 heads, MLP 192, mean pooling, linear head."""

    def __init__(self, outputs, width=96):
        super().__init__()
        self.patch = nn.Linear(3 * 8 * 8, width)
        self.position = nn.Parameter(torch.randn(1, 16, width) * 0.02)
        self.blocks = nn.Sequential(Block(width, 4, 192), Block(width, 4, 192))
        self.head = nn.Linear(width, outputs)

    def forward(self, x):
        patches = F.unfold(x, kernel_size=8, stride=8).transpose(1, 2)
        return self.head(self.blocks(self.patch(patches) + self.position).mean(1))


def build(name, outputs):
    """The design of crossings/training.py with configurable channels, or the small ViT."""
    if name == "vit":
        return ViT(outputs)
    channels, residual, _ = NETWORKS[name]
    layers, previous = [], 3
    for i, width in enumerate(channels):
        layers.extend((nn.Conv2d(previous, width, 3, stride=2, padding=1), nn.ReLU()))
        if residual and i:
            layers.append(Residual(width))
        previous = width
    return nn.Sequential(*layers, nn.AvgPool2d(2), nn.Flatten(), nn.Linear(4 * channels[-1], outputs))


def configs(cfg):
    widths = sorted({STREAMS[s][2] for s in cfg["streams"]})
    return [(n, w) for n in cfg["networks"] for w in widths]


def key(name, width):
    return f"{name}/{width}"


class Bench:
    """Panel, networks, scorer and training state shared by all timed work."""

    def __init__(self, cfg, project):
        self.cfg = cfg
        uses_mps = any(NETWORKS[n][2] == "mps" for n in cfg["networks"])
        if uses_mps:
            if not torch.backends.mps.is_available():
                raise RuntimeError("MPS required")
            if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
                raise RuntimeError("Set PYTORCH_ENABLE_MPS_FALLBACK=0")
        self.classify = self.read_bits = None
        self.Packed = None
        self.scorer = "argmax"
        if project is not None:
            for sub in ("syncstudy", "plaincheck"):
                sys.path.append(str(Path(project) / sub))
            try:
                from fused import classify, read_bits

                self.classify, self.read_bits, self.scorer = classify, read_bits, "fused"
            except Exception as e:  # equivalent path below, used by every arm
                print("fused scorer unavailable:", scrub(e))
            from packed import Packed

            self.Packed = Packed
        rng = torch.Generator().manual_seed(SEEDS["panel"])
        x = torch.rand(PANEL, 3, 32, 32, generator=rng).mul_(2).sub_(1)
        labels = {w: torch.randint(0, w, (PANEL,), generator=rng) for w in (100, 200)}
        order = torch.randperm(PANEL, generator=rng)
        x = x[order].contiguous()
        labels = {w: y[order].contiguous() for w, y in labels.items()}
        devices = sorted({NETWORKS[n][2] for n in cfg["networks"]})
        self.x = {d: x.to(d) for d in devices}
        self.y = {(d, w): y.to(d) for d in devices for w, y in labels.items()}
        self.nets = {}
        for name, width in configs(cfg):
            torch.manual_seed(SEEDS["weights"] + width)
            self.nets[name, width] = build(name, width).to(NETWORKS[name][2]).eval()
        self.pool = {}
        self.trainers = {}

    def threads(self, device):
        n = self.cfg["cpu_threads" if device == "cpu" else "mps_host_threads"]
        if torch.get_num_threads() != n:
            torch.set_num_threads(n)

    def sync(self, device):
        if device == "mps":
            torch.mps.synchronize()

    def bits(self, net, device, width, left, right):
        """One chunk: forward, argmax == label and finite check on device, bits to host."""
        x, y = self.x[device][left:right], self.y[device, width][left:right]
        logits = net(x)
        if device == "mps" and self.classify is not None:
            return self.read_bits(self.classify(logits, y))
        finite = torch.isfinite(logits).all(1)
        codes = torch.where(finite, logits.argmax(1).eq(y).to(torch.uint8), 2).to(torch.uint8)
        bits = codes.cpu().numpy()
        if bits.max() > 1:
            raise ValueError("Nonfinite logits")
        return bits

    def scorer_for(self, net, device, width):
        def score(left, right):
            return int(self.bits(net, device, width, left, right).sum())

        return score

    def warm_chunks(self, passes):
        """Compile every chunk shape on every network and check bits against a CPU argmax."""
        sizes = chunk_sizes()
        for (name, width), net in self.nets.items():
            device = NETWORKS[name][2]
            self.threads(device)
            with torch.inference_mode():
                for p in range(passes):
                    for m in sizes:
                        left = chunk_offset(m)
                        bits = self.bits(net, device, width, left, left + m)
                        if p == 0 and m in (368, 512, PANEL):
                            logits = net(self.x[device][left : left + m]).cpu()
                            y = self.y[device, width][left : left + m].cpu()
                            agree = (logits.argmax(1).eq(y).numpy() == bits.astype(bool)).mean()
                            if agree < 0.999:
                                raise ValueError("Scorer disagrees with argmax")
            self.sync(device)

    # ---- training work (plain and residual only, on their study's optimizer)

    def optimizer(self, name, net):
        if name == "plain":
            if self.Packed is None:
                raise RuntimeError("--project needed for the packed optimizer")
            return self.Packed(net)
        return torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)

    def training_pool(self, width):
        if width not in self.pool:
            rng = torch.Generator().manual_seed(SEEDS["training_data"] + width)
            n = self.cfg["train_pool"]
            x = torch.rand(n, 3, 32, 32, generator=rng).mul_(2).sub_(1)
            y = torch.randint(0, width, (n,), generator=rng)
            self.pool[width] = (x.to("mps"), y.to("mps"))
        return self.pool[width]

    def setup(self, name, width, seed):
        """An attempt's fixed set-up: network, optimizer and batch indices."""
        torch.manual_seed(seed)
        net = build(name, width).to("mps")
        opt = self.optimizer(name, net)
        order = np.random.default_rng(seed).integers(
            self.cfg["train_pool"], size=(self.cfg["budget"], self.cfg["batch"])
        )
        return net, opt, torch.from_numpy(order).to("mps")

    def updates(self, net, opt, order, width, first, last):
        x, y = self.pool[width]
        net.train()
        for b in range(first, last):
            idx = order[b]
            opt.zero_grad()
            loss = F.cross_entropy(net(x.index_select(0, idx)), y.index_select(0, idx))
            loss.backward()
            opt.step()
        net.eval()

    def trainable(self):
        return [(n, w) for n, w in configs(self.cfg) if n in ("plain", "residual")]

    def warm_training(self):
        if not self.trainable():
            return
        self.threads("mps")
        for name, width in self.trainable():
            self.training_pool(width)
            net, opt, order = self.setup(name, width, SEEDS["weights"])
            self.updates(net, opt, order, width, 0, 20)
            torch.mps.synchronize()
            self.trainers[name, width] = (net, opt, order)


def price_phase(bench, reps, seed):
    """Interleaved passes over every chunk, ten-update block and set-up, in random order."""
    cfg = bench.cfg
    jobs = [(n, w, "chunk", m) for n, w in configs(cfg) for m in chunk_sizes()]
    jobs += [(n, w, kind, 0) for n, w in bench.trainable() for kind in ("update", "setup")]
    rng = np.random.default_rng(seed)
    raw = {}
    loads = []
    for _ in range(reps):
        loads.append(list(os.getloadavg()))
        for j in rng.permutation(len(jobs)):
            name, width, kind, m = jobs[j]
            device = NETWORKS[name][2]
            bench.threads(device)
            bench.sync(device)
            if kind == "chunk":
                net = bench.nets[name, width]
                left = chunk_offset(m)
                with torch.inference_mode():
                    start = clock()
                    int(bench.bits(net, device, width, left, left + m).sum())
                    elapsed = clock() - start
            elif kind == "update":
                net, opt, order = bench.trainers[name, width]
                start = clock()
                bench.updates(net, opt, order, width, 0, cfg["block"])
                torch.mps.synchronize()
                elapsed = clock() - start
            else:
                start = clock()
                made = bench.setup(name, width, SEEDS["weights"])
                torch.mps.synchronize()
                elapsed = clock() - start
                del made
            entry = raw.setdefault(key(name, width), dict(chunk={}, update=[], setup=[]))
            if kind == "chunk":
                entry["chunk"].setdefault(str(m), []).append(elapsed / 1000)
            else:
                entry[kind].append(elapsed / 1000)
    return raw, loads


class Prices:
    """Raw microseconds per repetition for one network/width."""

    def __init__(self, entry):
        self.sizes = tuple(sorted(int(m) for m in entry["chunk"]))
        self.chunk = np.array([entry["chunk"][str(m)] for m in self.sizes]).T  # [rep, size]
        self.update = np.array(entry["update"])
        self.setup = np.array(entry["setup"])
        self.mean = dict(zip(self.sizes, self.chunk.mean(0)))


# ----------------------------------------------------------------------------- phase 1


def cmd_prices(cfg, project, out):
    path = out / "prices.json"
    if path.exists():
        raise FileExistsError("prices.json exists; results are never overwritten")
    start = clock()
    bench = Bench(cfg, project)
    bench.warm_chunks(cfg["warm_passes"])
    bench.warm_training()
    warm = (clock() - start) / 1e9
    raw, loads = price_phase(bench, cfg["price_reps"], SEEDS["price_order"])
    write_new(
        path,
        dict(
            environment=environment(),
            utc=utc(),
            config=cfg,
            seeds=SEEDS,
            scorer=bench.scorer,
            units="microseconds",
            warm_s=warm,
            elapsed_s=(clock() - start) / 1e9,
            loads=loads,
            raw=raw,
        ),
    )
    print("wrote prices.json")


# ----------------------------------------------------------------------------- predictions


def predict_cell(cfg, prices, starts, target, index):
    """Policies, predicted savings and intervals for one cell from calibration counts."""
    N, lengths = PANEL, lengths_for()
    sizes = list(prices.sizes)
    pool = np.concatenate([s["counts"] for s in starts])
    t = prices.mean
    adaptive = Adaptive(pool, N, lengths, target)
    policy, lam, risk = adaptive.fit(t)
    X = adaptive.geo.X
    n1, c1, _ = best_single(pool, N, lengths, target, t)
    n2, c2 = image_only(pool, N, lengths, target)
    geo = adaptive.geo
    policies = {
        "single": Policy.single(n1, c1, lengths, X),
        "adaptive": policy,
        "imageonly": Policy.single(n2, c2, lengths, X),
    }
    Ks = np.unique(pool)
    # counts per start over the distinct K
    H = np.array([[np.sum(np.asarray(s["counts"]) == k) for k in Ks] for s in starts], float)
    weight = H.sum(0) / H.sum()
    B, S = cfg["predict_boot"], len(starts)
    arms = {"full": dict(predicted_us=t[N], saving=0.0, interval=[0.0, 0.0])}
    for a, (arm, pol) in enumerate(policies.items()):
        worst = verify_risk(pol, geo, target)
        P, rejected, chunks = path_table(pol, geo, Ks)
        U = use_matrix(chunks, sizes)
        per_count = P @ U  # expected number of chunks of each size, for each K
        mean_uses = weight @ per_count
        predicted = float(mean_uses @ prices.chunk.mean(0))
        # Same draws for every arm of a cell (common starts, price passes and counts).
        rng = np.random.default_rng([SEEDS["predict_bootstrap"], index])
        mult = rng.multinomial(S, np.full(S, 1 / S), size=B)
        reps = prices.chunk.shape[0]
        passes = rng.multinomial(reps, np.full(reps, 1 / reps), size=B) / reps
        boot_t = passes @ prices.chunk
        w = mult @ H
        w /= w.sum(1, keepdims=True)
        drawn = rng.multinomial(cfg["eval_checks"], w)
        rng_paths = np.random.default_rng([SEEDS["predict_bootstrap"], index, a])
        uses = np.zeros((B, len(sizes)))
        for k in range(len(Ks)):
            row = np.clip(P[k], 0, None)
            uses += rng_paths.multinomial(drawn[:, k], row / row.sum()) @ U
        uses /= cfg["eval_checks"]
        full = boot_t[:, sizes.index(N)]
        boot = 100 * (1 - (uses * boot_t).sum(1) / full)
        arms[arm] = dict(
            predicted_us=predicted,
            saving=100 * (1 - predicted / t[N]),
            interval=np.quantile(boot, [0.025, 0.975]).tolist(),
            worst_risk=worst,
            policy_sha256=pol.digest(),
            reject_probability=float(weight @ P[:, rejected].sum(1)),
        )
    for arm, n, c in (("single", n1, c1), ("imageonly", n2, c2)):
        arms[arm].update(n=n, cutoff=c)
    arms["adaptive"].update(lam=lam, risk_at_target=risk, first=policy.first)
    # Dimensionless look price at the chosen single look. phi: share of calibration checks that
    # fail; pi(n): rejection probability of a failing check; G = t(N - n).
    failing = pool[pool < target]
    phi = len(failing) / len(pool)
    pi = 1 - mixture_tail(failing, N, n1, c1) if len(failing) else 0.0
    r = t[n1] + t[N - n1] - t[N]
    gain = phi * pi * t[N - n1]
    # PROTOCOL.md's rho: the minimum of the same ratio over all look lengths.
    ratios = {}
    if len(failing):
        cuts = cutoffs(N, lengths, target)
        for n in lengths:
            power = 1 - mixture_tail(failing, N, n, cuts[n])
            if power > 1e-12:
                ratios[n] = (t[n] + t[N - n] - t[N]) / (phi * power * t[N - n])
    n_min = min(ratios, key=ratios.get) if ratios else None
    cell = dict(
        rho_min=ratios[n_min] if ratios else None,
        rho_min_n=n_min,
        arms=arms,
        phi=phi,
        pi=pi,
        r_us=r,
        rho=r / gain if gain > 0 else None,
        calibration_checks=len(pool),
        calibration_starts=S,
    )
    return cell, policies


def decision(interval):
    lo, hi = interval
    return "screen" if lo > 0 else "full" if hi < 0 else "abstain"


def replay_schedules(stream, calibration, evaluation, target):
    """Per start, the checks of each replay arm as (step, count) and whether a hit is assumed."""
    hits = [s["stop"] for s in evaluation if s["solved"]]
    prior = [s["stop"] for s in calibration if s["solved"]]
    if not hits or not prior:
        raise ValueError(f"No archived hit for {stream}")
    early, early_prior = min(hits), min(prior)
    out = []
    for s in evaluation:
        checks = list(zip(s["steps"], s["counts"]))
        late = [c for c in checks if c[0] >= early]
        assumed = s["solved"] and s["stop"] < early_prior
        if assumed:
            # Unobserved continuation: optimistically assumed to hit at the first late check.
            late_prior = [(early_prior, s["counts"][-1])]
        else:
            late_prior = [c for c in checks if c[0] >= early_prior]
        arms = dict(
            full=checks,
            single=checks,
            adaptive=checks,
            late_hindsight=late,
            late_prior=late_prior,
            late_hindsight_adaptive=late,
        )
        stops = {a: (arms[a][-1][0] if arms[a] else s["stop"]) for a in REPLAY_ARMS}
        out.append(dict(seed=s["seed"], stop=s["stop"], stops=stops, arms=arms, assumed=assumed))
    return out, early, early_prior


def arm_policy(arm, policies):
    name = {"single": "single", "adaptive": "adaptive", "late_hindsight_adaptive": "adaptive"}
    return policies[name[arm]] if arm in name else None


def predict_replay(cfg, prices, policies, schedules, index):
    """Price-transfer prediction: archived evaluation schedules priced with phase 1 prices."""
    N = PANEL
    sizes = list(prices.sizes)
    counts = [k for s in schedules for arm in REPLAY_ARMS for _, k in s["arms"][arm]]
    Ks = np.unique(counts)
    pols = {arm: arm_policy(arm, policies) for arm in REPLAY_ARMS}
    X = max(int(Ks.max()) + 1, max(p.actions.shape[1] for p in pols.values() if p))
    geo = Geometry(N, lengths_for(), X)
    uses, updates = {}, {}
    for arm, pol in pols.items():
        if pol is None:
            per_count = np.zeros((len(Ks), len(sizes)))
            per_count[:, sizes.index(N)] = 1
        else:
            P, _, chunks = path_table(pol, geo, Ks)
            per_count = P @ use_matrix(chunks, sizes)
        uses[arm] = np.array(
            [
                sum(
                    (per_count[np.searchsorted(Ks, k)] for _, k in s["arms"][arm]),
                    np.zeros(len(sizes)),
                )
                for s in schedules
            ]
        )
        updates[arm] = np.array([s["stops"][arm] / cfg["block"] for s in schedules])
    S, B = len(schedules), cfg["predict_boot"]
    rng = np.random.default_rng([SEEDS["replay_bootstrap"], index])
    mult = rng.multinomial(S, np.full(S, 1 / S), size=B)
    reps = prices.chunk.shape[0]
    passes = rng.multinomial(reps, np.full(reps, 1 / reps), size=B) / reps
    t, u, v = passes @ prices.chunk, passes @ prices.update, passes @ prices.setup
    point, boot = {}, {}
    for arm in REPLAY_ARMS:
        point[arm] = float(
            uses[arm].sum(0) @ prices.chunk.mean(0)
            + updates[arm].sum() * prices.update.mean()
            + S * prices.setup.mean()
        )
        boot[arm] = ((mult @ uses[arm]) * t).sum(1) + (mult @ updates[arm]) * u + S * v
    return {
        arm: dict(
            total_us=point[arm],
            saving=100 * (1 - point[arm] / point["full"]),
            interval=np.quantile(100 * (1 - boot[arm] / boot["full"]), [0.025, 0.975]).tolist(),
        )
        for arm in REPLAY_ARMS
    }


def cells_of(cfg):
    return [(n, s) for n in cfg["networks"] for s in cfg["streams"]]


def policies_bytes(out, tables):
    """policies.json holds no time stamp, so it can be rebuilt byte for byte."""
    return (
        encode(
            dict(
                environment=environment(),
                prices_sha256=sha256(out / "prices.json"),
                adaptive=tables,
            )
        )
        + "\n"
    ).encode()


def rebuild_policies(cfg, project, out):
    """predictions.json already exists: recompute the adaptive tables and compare, only."""
    predictions = read_json(out / "predictions.json")
    price_file = read_json(out / "prices.json")
    if predictions["config"] != cfg or predictions["prices_sha256"] != sha256(out / "prices.json"):
        raise ValueError("predictions.json does not belong to this configuration and prices")
    tables, calibration = {}, {}
    for name, stream in cells_of(cfg):
        if stream not in calibration:
            calibration[stream], digest = streams_for(cfg, project, stream, "calibration")
            if digest != predictions["inputs_sha256"][stream + "/calibration"]:
                raise ValueError("Calibration input changed")
        _, _, width, target = STREAMS[stream]
        pool = np.concatenate([s["counts"] for s in calibration[stream]])
        prices = Prices(price_file["raw"][key(name, width)])
        policy = Adaptive(pool, PANEL, lengths_for(), target).fit(prices.mean)[0]
        cid = f"{name}|{stream}"
        if policy.digest() != predictions["cells"][cid]["arms"]["adaptive"]["policy_sha256"]:
            raise ValueError(f"Rebuilt policy differs for {cid}")
        tables[cid] = policy.to_json()
    data = policies_bytes(out, tables)
    if hashlib.sha256(data).hexdigest() != predictions["policies_sha256"]:
        raise ValueError("Rebuilt policies.json differs from the frozen hash")
    path = out / "policies.json"
    if not path.exists():
        with open(path, "xb") as f:
            f.write(data)
        print("rebuilt policies.json, identical to the frozen hash")
    elif path.read_bytes() == data:
        print("policies.json matches the rebuild byte for byte")
    else:
        raise ValueError("policies.json on disk differs from the rebuild")


def cmd_predict(cfg, project, out):
    path = out / "predictions.json"
    if path.exists():
        return rebuild_policies(cfg, project, out)
    if (out / "policies.json").exists():
        raise FileExistsError("policies.json without predictions.json; preserve and report")
    start = clock()
    price_file = read_json(out / "prices.json")
    if price_file["config"] != cfg:
        raise ValueError("prices.json was made with another configuration")
    calibration, inputs = {}, {}
    for stream in cfg["streams"]:
        calibration[stream], inputs[stream + "/calibration"] = streams_for(
            cfg, project, stream, "calibration"
        )
    cells, policies = {}, {}
    for i, (name, stream) in enumerate(cells_of(cfg)):
        _, _, width, target = STREAMS[stream]
        prices = Prices(price_file["raw"][key(name, width)])
        cell, pols = predict_cell(cfg, prices, calibration[stream], target, i)
        single = cell["arms"]["single"]
        cell["rule"] = decision(single["interval"])
        cell["rule_adaptive"] = decision(cell["arms"]["adaptive"]["interval"])
        cell["point_rule"] = "screen" if single["saving"] > 0 else "full"
        cells[f"{name}|{stream}"] = cell
        policies[f"{name}|{stream}"] = pols
        print("cell", i + 1, "of", len(cells_of(cfg)), flush=True)
    # The replay part alone may see the evaluation stream: schedules and counts.
    replay = {}
    for i, stream in enumerate(cfg["streams"]):
        model, _, width, target = STREAMS[stream]
        if model not in cfg["networks"]:
            continue
        evaluation, inputs[stream + "/evaluation"] = streams_for(cfg, project, stream, "evaluation")
        evaluation = evaluation[: cfg["replay_starts"]]
        schedules, early, early_prior = replay_schedules(
            stream, calibration[stream], evaluation, target
        )
        prices = Prices(price_file["raw"][key(model, width)])
        replay[stream] = dict(
            network=model,
            early_hindsight=early,
            early_prior=early_prior,
            last_step=cfg["budget"],
            assumed_starts=sum(s["assumed"] for s in schedules),
            starts=len(schedules),
            arms=predict_replay(cfg, prices, policies[f"{model}|{stream}"], schedules, i),
        )
    table_bytes = policies_bytes(
        out, {c: p["adaptive"].to_json() for c, p in policies.items()}
    )
    with open(out / "policies.json", "xb") as f:
        f.write(table_bytes)
    write_new(
        path,
        dict(
            environment=environment(),
            utc=utc(),
            config=cfg,
            seeds=SEEDS,
            prices_sha256=sha256(out / "prices.json"),
            inputs_sha256=inputs,
            policies_sha256=hashlib.sha256(table_bytes).hexdigest(),
            elapsed_s=(clock() - start) / 1e9,
            cells=cells,
            replay_label="price-transfer prediction from archived evaluation schedules and counts;"
            " not a forecast of counts",
            replay=replay,
        ),
    )
    print("predictions.json sha256", sha256(path))


def load_frozen(cfg, out):
    path = out / "predictions.json"
    if not path.exists():
        raise RuntimeError("Refusing to run: predictions.json is missing")
    predictions = read_json(path)
    if predictions["config"] != cfg:
        raise ValueError("predictions.json was made with another configuration")
    if predictions["prices_sha256"] != sha256(out / "prices.json"):
        raise ValueError("prices.json changed after predictions")
    return predictions, sha256(path)


def load_policies(out, predictions):
    """Every policy of every cell, refused unless it matches its frozen hash."""
    path = out / "policies.json"
    if not path.exists() or sha256(path) != predictions["policies_sha256"]:
        raise RuntimeError("policies.json is missing or changed; `predict` rebuilds a missing one")
    tables = read_json(path)["adaptive"]
    lengths = lengths_for()
    out_ = {}
    for cid, cell in predictions["cells"].items():
        arms = cell["arms"]
        pols = dict(full=None, adaptive=Policy.from_json(tables[cid]))
        for a in ("single", "imageonly"):
            n, c = arms[a]["n"], arms[a]["cutoff"]
            pols[a] = Policy.single(n, c, lengths, max(c + 1, 1))
        for a, pol in pols.items():
            if pol is not None and pol.digest() != arms[a]["policy_sha256"]:
                raise ValueError(f"Policy hash mismatch for {cid} {a}")
        out_[cid] = pols
    return out_


# ----------------------------------------------------------------------------- phase 2 and 3


def time_check(bench, net, device, width, policy, prefix):
    """One timed arm of one check. The last host read ends all of the arm's device work."""
    score = bench.scorer_for(net, device, width)
    bench.sync(device)
    start = clock()
    ends, rejected = play(policy, prefix, PANEL, score)
    elapsed = clock() - start
    return dict(ends=ends, rejected=rejected, us=elapsed / 1000)


ARM_LETTER = dict(full="f", single="s", adaptive="a", imageonly="i")
ROW_COLUMNS = "s,h,c,K,o,f_us,s_us,a_us,i_us,s_p,a_p,i_p,x"
REPLAY_COLUMNS = "stream,seed,arm,pos,us,updates,checks,miss,assumed,skipped,stop,paths"


def path_text(ends, rejected):
    text = ".".join("F" if e == PANEL else str(e // STEP) for e in ends)
    return text + ("r" if rejected else "")


def path_parse(text):
    rejected = text.endswith("r")
    ends = [PANEL if p == "F" else int(p) * STEP for p in text.rstrip("r").split(".")]
    return ends, rejected


def csv_head(digest, scorer, columns):
    meta = dict(
        environment=environment(),
        utc=utc(),
        seeds=SEEDS,
        scorer=scorer,
        predictions_sha256=digest,
    )
    return "# " + encode(meta) + "\n" + columns + "\n"


def cmd_run(cfg, project, out):
    predictions, digest = load_frozen(cfg, out)
    frozen = load_policies(out, predictions)
    row_paths = {n: out / f"rows_{n}.csv" for n in cfg["networks"]}
    if any(p.exists() for p in row_paths.values()) or (out / "prices_drift.json").exists():
        raise FileExistsError("Run output exists; no reruns")
    start = clock()
    lengths = lengths_for()
    cells = cells_of(cfg)
    checks = {}
    for i, (name, stream) in enumerate(cells):
        evaluation, _ = streams_for(cfg, project, stream, "evaluation")
        pool = np.concatenate([s["counts"] for s in evaluation])
        rng = np.random.default_rng([SEEDS["checks"], i])
        Ks = rng.choice(pool, size=cfg["eval_checks"], replace=True)
        checks[i] = [(int(K), chain(rng, int(K), lengths, PANEL)) for K in Ks]
    bench = Bench(cfg, project)
    bench.warm_chunks(cfg["warm_passes"])
    bench.warm_training()  # only for the drift prices that follow
    policies = {i: frozen[f"{n}|{s}"] for i, (n, s) in enumerate(cells)}
    order_rng = np.random.default_rng(SEEDS["cell_order"])
    arm_rng = np.random.default_rng(SEEDS["arm_order"])
    half = cfg["eval_checks"] // 2
    for path in row_paths.values():
        with open(path, "x") as f:
            f.write(csv_head(digest, bench.scorer, ROW_COLUMNS))
    for h in (0, 1):
        for i in order_rng.permutation(len(cells)):
            i = int(i)
            name, stream = cells[i]
            width = STREAMS[stream][2]
            device = NETWORKS[name][2]
            net = bench.nets[name, width]
            bench.threads(device)
            log_event(out, command="run", event="half", cell=f"{name}|{stream}", half=h)
            lines = []
            part = range(0, half) if h == 0 else range(half, cfg["eval_checks"])
            with torch.inference_mode():
                # untimed touch so that a half cell does not start on a cold network
                time_check(bench, net, device, width, None, None)
                for c in part:
                    K, prefix = checks[i][c]
                    order = [CELL_ARMS[j] for j in arm_rng.permutation(len(CELL_ARMS))]
                    arms = {
                        a: time_check(bench, net, device, width, policies[i][a], prefix)
                        for a in order
                    }
                    lines.append(
                        [stream, h, c, K, "".join(ARM_LETTER[a] for a in order)]
                        + [round(arms[a]["us"]) for a in CELL_ARMS]
                        + [path_text(arms[a]["ends"], arms[a]["rejected"]) for a in CELL_ARMS[1:]]
                        + [";".join(str(prefix[n]) for n in lengths)]
                    )
            with open(row_paths[name], "a") as f:
                f.write("".join(",".join(map(str, r)) + "\n" for r in lines))
                f.flush()
                os.fsync(f.fileno())
            print("half", h + 1, "cell", name, stream, flush=True)
    evaluated = (clock() - start) / 1e9
    raw, loads = price_phase(bench, cfg["drift_reps"], SEEDS["drift_order"])
    write_new(
        out / "prices_drift.json",
        dict(
            environment=environment(),
            utc=utc(),
            config=cfg,
            seeds=SEEDS,
            predictions_sha256=digest,
            units="microseconds",
            evaluation_elapsed_s=evaluated,
            elapsed_s=(clock() - start) / 1e9,
            loads=loads,
            raw=raw,
        ),
    )
    print("wrote rows_<network>.csv and prices_drift.json")


# ----------------------------------------------------------------------------- whole-loop replay


def run_attempt(bench, name, width, seed, checks, policy, prefixes, target):
    """A synthetic attempt: set-up, updates up to each scheduled check, the check, stop."""
    torch.mps.synchronize()
    start = clock()
    net, opt, order = bench.setup(name, width, seed)
    score = bench.scorer_for(net, "mps", width)
    step, records, miss = 0, [], False
    for at, count in checks:
        bench.updates(net, opt, order, width, step, at)
        step = at
        with torch.inference_mode():
            ends, rejected = play(policy, prefixes[at], PANEL, score)
        records.append(dict(step=at, K=count, ends=ends, rejected=rejected))
        if rejected and count >= target:
            miss = True
            break
    torch.mps.synchronize()
    elapsed = clock() - start
    return dict(us=elapsed / 1000, updates=step, miss=miss, checks=records)


def cmd_replay(cfg, project, out):
    predictions, digest = load_frozen(cfg, out)
    frozen = load_policies(out, predictions)
    replay_paths = {s: out / f"replay_{s}.csv" for s in predictions["replay"]}
    if any(p.exists() for p in replay_paths.values()):
        raise FileExistsError("Replay output exists; no reruns")
    lengths = lengths_for()
    plans = []
    for d, stream in enumerate(cfg["streams"]):
        if stream not in predictions["replay"]:
            continue
        model, _, width, target = STREAMS[stream]
        calibration, _ = streams_for(cfg, project, stream, "calibration")
        evaluation, _ = streams_for(cfg, project, stream, "evaluation")
        schedules, early, early_prior = replay_schedules(
            stream, calibration, evaluation[: cfg["replay_starts"]], target
        )
        info = predictions["replay"][stream]
        if (early, early_prior) != (info["early_hindsight"], info["early_prior"]):
            raise ValueError("Schedules differ from the frozen predictions")
        pols = {a: arm_policy(a, frozen[f"{model}|{stream}"]) for a in REPLAY_ARMS}
        for i, s in enumerate(schedules):
            rng = np.random.default_rng([SEEDS["replay_chain"], d, i])
            counts = {}
            for arm in REPLAY_ARMS:  # `full` first: archived counts precede an assumed hit
                for step, k in s["arms"][arm]:
                    counts.setdefault(step, k)
            prefixes = {step: chain(rng, counts[step], lengths, PANEL) for step in sorted(counts)}
            extra = {}
            for step, k in s["arms"]["late_prior"]:
                if k != counts[step]:
                    extra[step] = chain(rng, k, lengths, PANEL)
            plans.append((stream, model, width, target, s, pols, prefixes, extra))
    start = clock()
    bench = Bench(cfg, project)
    bench.warm_chunks(cfg["warm_passes"])
    bench.warm_training()
    rng = np.random.default_rng(SEEDS["replay_order"])
    for p in replay_paths.values():
        with open(p, "x") as f:
            f.write(csv_head(digest, bench.scorer, REPLAY_COLUMNS))
    bench.threads("mps")
    warmed = set()
    for n, j in enumerate(rng.permutation(len(plans))):
        stream, model, width, target, s, pols, prefixes, extra = plans[j]
        if stream not in warmed:
            # untimed rehearsal of every arm once per stream
            for arm in REPLAY_ARMS:
                pre = prefixes | extra if arm == "late_prior" else prefixes
                run_attempt(
                    bench, model, width, s["seed"], s["arms"][arm][:2], pols[arm], pre, target
                )
            warmed.add(stream)
        order = [REPLAY_ARMS[k] for k in rng.permutation(len(REPLAY_ARMS))]
        log_event(out, command="replay", event="start", stream=stream, seed=s["seed"])
        arms = {}
        for arm in order:
            pre = prefixes | extra if arm == "late_prior" else prefixes
            arms[arm] = run_attempt(
                bench, model, width, s["seed"], s["arms"][arm], pols[arm], pre, target
            )
        lines = []
        for arm in REPLAY_ARMS:
            r = arms[arm]
            paths = ""
            if pols[arm] is not None:
                paths = "|".join(path_text(c["ends"], c["rejected"]) for c in r["checks"])
            lines.append(
                [
                    stream,
                    s["seed"],
                    arm,
                    order.index(arm),
                    round(r["us"]),
                    r["updates"],
                    len(r["checks"]),
                    int(r["miss"]),
                    int(s["assumed"]),
                    len(s["arms"]["full"]) - len(s["arms"]["late_hindsight"]),
                    s["stop"],
                    paths,
                ]
            )
        with open(replay_paths[stream], "a") as f:
            f.write("".join(",".join(map(str, r)) + "\n" for r in lines))
            f.flush()
            os.fsync(f.fileno())
        print("start", n + 1, "of", len(plans), flush=True)
    log_event(out, command="replay", event="timed", elapsed_s=(clock() - start) / 1e9)


# ----------------------------------------------------------------------------- analysis


def saving_interval(arm, full, weights):
    boot = 100 * (1 - (weights @ arm) / (weights @ full))
    return dict(
        saving=float(100 * (1 - arm.sum() / full.sum())),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def bootstrap_weights(rng, n, B):
    return rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float)


def excludes_zero(interval):
    return interval[0] > 0 or interval[1] < 0


def analyze_cells(cfg, predictions, price_file, drift_file, rows):
    cells = {}
    grouped = {}
    for r in rows:
        grouped.setdefault(r["cell"], []).append(r)
    drift = {}
    for k in price_file["raw"]:
        before = Prices(price_file["raw"][k])
        after = Prices(drift_file["raw"][k])
        ratio = {f"chunk{m}": after.mean[m] / before.mean[m] - 1 for m in before.sizes}
        if len(before.update):
            ratio["update"] = after.update.mean() / before.update.mean() - 1
            ratio["setup"] = after.setup.mean() / before.setup.mean() - 1
        drift[k] = dict(
            max_abs=float(max(abs(v) for v in ratio.values())),
            over_10_percent={a: float(v) for a, v in ratio.items() if abs(v) > 0.10},
        )
    for i, (name, stream) in enumerate(cells_of(cfg)):
        cid = f"{name}|{stream}"
        data = grouped.get(cid, [])
        if len(data) != cfg["eval_checks"]:
            raise ValueError(f"{cid}: {len(data)} of {cfg['eval_checks']} checks; incomplete run")
        prices = Prices(price_file["raw"][key(name, STREAMS[stream][2])])
        pred = predictions["cells"][cid]
        times = {a: np.array([r["arms"][a]["us"] for r in data]) for a in CELL_ARMS}
        priced = {
            a: np.array([path_cost(r["arms"][a]["ends"], prices.mean) for r in data])
            for a in CELL_ARMS
        }
        W = bootstrap_weights(
            np.random.default_rng([SEEDS["analysis"], i]), len(data), cfg["analysis_boot"]
        )
        entry = dict(
            rho=pred["rho"],
            rho_min=pred["rho_min"],
            rule=pred["rule"],
            point_rule=pred["point_rule"],
            arms={},
        )
        for a in CELL_ARMS:
            m = saving_interval(times[a], times["full"], W)
            p = pred["arms"][a]
            # Actual evaluation paths priced with phase 1 prices, relative to priced full.
            on_paths = float(100 * (1 - priced[a].sum() / priced["full"].sum()))
            passing = [r for r in data if r["K"] >= STREAMS[stream][3]]
            entry["arms"][a] = dict(
                measured=m["saving"],
                measured_interval=m["interval"],
                predicted=p["saving"],
                predicted_interval=p["interval"],
                priced_paths=on_paths,
                price_error=m["saving"] - on_paths,
                count_shift=on_paths - p["saving"],
                time_percent_of_full=100 - m["saving"],
                total_us=float(times[a].sum()),
                rejected=sum(r["arms"][a]["rejected"] for r in data),
                misses=sum(r["arms"][a]["rejected"] for r in passing),
            )
        entry["price_drift_over_10_percent"] = bool(
            drift[key(name, STREAMS[stream][2])]["over_10_percent"]
        )
        cells[cid] = entry
    return cells, drift


def declared(cells):
    pairs = [(c, a, v["arms"][a]) for c, v in cells.items() for a in ("single", "adaptive")]
    sure = [p for p in pairs if excludes_zero(p[2]["predicted_interval"])]
    lose = sum(p[2]["predicted_interval"][1] < 0 for p in sure)
    save = len(sure) - lose
    agree = sum((p[2]["measured"] > 0) == (p[2]["predicted_interval"][0] > 0) for p in sure)
    x = np.array([p[2]["predicted"] for p in pairs])
    y = np.array([p[2]["measured"] for p in pairs])
    slope = float(np.polyfit(x, y, 1)[0]) if np.ptp(x) > 0 else None
    error = float(np.median(np.abs(y - x)))

    def mean_time(arm):
        return float(np.mean([v["arms"][arm]["time_percent_of_full"] for v in cells.values()]))

    def rule_time(which, arm):
        return float(
            np.mean(
                [
                    v["arms"][arm]["time_percent_of_full"] if v[which] == "screen" else 100.0
                    for v in cells.values()
                ]
            )
        )

    alternatives = dict(
        always_single=mean_time("single"),
        always_imageonly=mean_time("imageonly"),
        never=100.0,
    )
    sign = rule_time("point_rule", "single")
    return dict(
        P1=dict(
            pairs=len(sure),
            predicted_lose=lose,
            predicted_save=save,
            agree=agree,
            informative=bool(lose >= 4 and save >= 4),
            met=bool(sure) and bool(agree >= 0.9 * len(sure)),
        ),
        P2=dict(
            pairs=len(pairs),
            slope=slope,
            median_abs_error=error,
            met=slope is not None and 0.8 <= slope <= 1.2 and error <= 3,
        ),
        P3=dict(
            sign_rule_percent_of_full=sign,
            cautious_rule_percent_of_full=rule_time("rule", "single"),
            alternatives=alternatives,
            met=sign <= min(alternatives.values()),
        ),
    )


def analyze_replay(cfg, predictions, price_file, rows):
    out = {}
    for d, stream in enumerate(s for s in cfg["streams"] if s in predictions["replay"]):
        data = sorted((r for r in rows if r["stream"] == stream), key=lambda r: r["seed"])
        info = predictions["replay"][stream]
        if len(data) != info["starts"]:
            raise ValueError(f"{stream}: {len(data)} of {info['starts']} starts; incomplete replay")
        model, _, width, _ = STREAMS[stream]
        prices = Prices(price_file["raw"][key(model, width)])
        W = bootstrap_weights(
            np.random.default_rng([SEEDS["analysis"], 100 + d]), len(data), cfg["analysis_boot"]
        )
        t = {a: np.array([r["arms"][a]["us"] for r in data]) for a in REPLAY_ARMS}
        skipped = np.array([r["skipped"] for r in data], float)

        def difference(a, b):
            diff = t[a] - t[b]
            return dict(
                total_us=float(diff.sum()),
                interval=np.quantile(W @ diff, [0.025, 0.975]).tolist(),
            )

        entry = dict(starts=len(data), arms={})
        for a in REPLAY_ARMS:
            entry["arms"][a] = dict(
                total_s=float(t[a].sum() / 1e6),
                predicted_total_s=info["arms"][a]["total_us"] / 1e6,
                predicted_saving=info["arms"][a]["saving"],
                predicted_interval=info["arms"][a]["interval"],
                misses=sum(r["arms"][a]["miss"] for r in data),
                **saving_interval(t[a], t["full"], W),
            )
        gain = t["full"] - t["late_hindsight"]
        if skipped.sum() > 0:
            count = W @ skipped
            boot = (W @ gain)[count > 0] / count[count > 0]
            entry["skipped_check_us"] = dict(
                value=float(gain.sum() / skipped.sum()),
                interval=np.quantile(boot, [0.025, 0.975]).tolist(),
                skipped_checks=int(skipped.sum()),
            )
        else:
            entry["skipped_check_us"] = None
        entry["adaptive_minus_late_hindsight"] = difference("adaptive", "late_hindsight")
        entry["late_hindsight_adaptive_minus_late_hindsight"] = difference(
            "late_hindsight_adaptive", "late_hindsight"
        )
        # late_prior if the assumed starts never hit and run to the budget, priced from phase 1.
        extra = 0.0
        for r in data:
            if r["assumed"]:
                more = (cfg["budget"] - info["early_prior"]) // cfg["block"]
                extra += more * (prices.update.mean() + prices.mean[PANEL])
        entry["late_prior_assumed_starts"] = sum(r["assumed"] for r in data)
        entry["late_prior_pessimistic_total_s"] = float((t["late_prior"].sum() + extra) / 1e6)
        entry["late_prior_pessimistic_saving"] = float(
            100 * (1 - (t["late_prior"].sum() + extra) / t["full"].sum())
        )
        if model == "residual":
            # Declared: the paired interval lies wholly below zero.
            d2 = entry["late_hindsight_adaptive_minus_late_hindsight"]
            entry["L1"] = bool(entry["adaptive_minus_late_hindsight"]["interval"][1] < 0)
            entry["L2"] = bool(d2["interval"][1] < 0)
        out[stream] = entry
    return out


def table(summary):
    lines = [
        "cell                               rho  sign    cautious  arm        predicted [95%]          "
        "measured [95%]           price  shift"
    ]

    def span(v, i):
        return f"{v:6.1f} [{i[0]:6.1f},{i[1]:6.1f}]"

    for cid, c in summary["cells"].items():
        rho = "  inf" if c["rho"] is None else f"{c['rho']:5.2f}"
        flag = " DRIFT>10%" if c["price_drift_over_10_percent"] else ""
        for a in CELL_ARMS[1:]:
            v = c["arms"][a]
            lines.append(
                f"{cid:32s} {rho}  {c['point_rule']:7s} {c['rule']:8s}  {a:10s} "
                f"{span(v['predicted'], v['predicted_interval'])}  "
                f"{span(v['measured'], v['measured_interval'])}  "
                f"{v['price_error']:5.1f}  {v['count_shift']:5.1f}{flag}"
            )
    lines.append("")
    for name in ("P1", "P2", "P3", "L1", "L2"):
        lines.append(f"{name}: {encode(summary['declared'][name])}")
    for stream, e in summary["replay"].items():
        lines.append("")
        lines.append(f"replay {stream} ({e['starts']} starts); saving against full, percent")
        for a, v in e["arms"].items():
            lines.append(
                f"  {a:25s} {v['total_s']:8.2f} s  {span(v['saving'], v['interval'])}  "
                f"price transfer {span(v['predicted_saving'], v['predicted_interval'])}  "
                f"misses {v['misses']}"
            )
        for k in (
            "skipped_check_us",
            "adaptive_minus_late_hindsight",
            "late_hindsight_adaptive_minus_late_hindsight",
            "late_prior_assumed_starts",
            "late_prior_pessimistic_saving",
            "L1",
            "L2",
        ):
            if k in e:
                lines.append(f"  {k}: {encode(e[k])}")
    return "\n".join(lines) + "\n"


def read_csv(path, digest):
    with open(path) as f:
        meta = json.loads(f.readline()[2:])
        if meta["predictions_sha256"] != digest:
            raise ValueError("Rows belong to other predictions")
        columns = f.readline().strip().split(",")
        return [dict(zip(columns, line.rstrip("\n").split(","))) for line in f]


def read_rows(cfg, out, digest):
    rows = []
    for name in cfg["networks"]:
        for r in read_csv(out / f"rows_{name}.csv", digest):
            arms = {}
            for a in CELL_ARMS:
                letter = ARM_LETTER[a]
                ends, rejected = path_parse("F" if a == "full" else r[letter + "_p"])
                arms[a] = dict(us=int(r[letter + "_us"]), ends=ends, rejected=rejected)
            rows.append(dict(cell=f"{name}|{r['s']}", K=int(r["K"]), arms=arms))
    return rows


def read_replay(predictions, out, digest):
    rows = {}
    for stream in predictions["replay"]:
        for r in read_csv(out / f"replay_{stream}.csv", digest):
            entry = rows.setdefault(
                (stream, int(r["seed"])),
                dict(
                    stream=stream,
                    seed=int(r["seed"]),
                    assumed=bool(int(r["assumed"])),
                    skipped=int(r["skipped"]),
                    arms={},
                ),
            )
            entry["arms"][r["arm"]] = dict(us=int(r["us"]), miss=bool(int(r["miss"])))
    if any(len(e["arms"]) != len(REPLAY_ARMS) for e in rows.values()):
        raise ValueError("A replay start lacks arms; incomplete replay")
    return list(rows.values())


def cmd_analyze(cfg, project, out):
    predictions, digest = load_frozen(cfg, out)
    price_file = read_json(out / "prices.json")
    drift_file = read_json(out / "prices_drift.json")
    cells, drift = analyze_cells(
        cfg, predictions, price_file, drift_file, read_rows(cfg, out, digest)
    )
    replay = analyze_replay(cfg, predictions, price_file, read_replay(predictions, out, digest))
    summary = dict(
        environment=environment(),
        utc=utc(),
        config=cfg,
        seeds=SEEDS,
        predictions_sha256=digest,
        declared=declared(cells),
        price_drift=drift,
        cells=cells,
        replay=replay,
    )
    # L1 and L2 are declared for BOTH residual streams.
    residual = [e for e in replay.values() if "L1" in e]
    for name in ("L1", "L2"):
        summary["declared"][name] = dict(
            streams=len(residual), met=len(residual) == 2 and all(e[name] for e in residual)
        )
    write_new(out / "summary.json", summary)
    text = table(summary)
    with open(out / "summary.txt", "x") as f:
        f.write(text)
    if cfg["smoke"] is None:
        print(text)
    else:
        print("wrote summary.json and summary.txt (smoke: not shown)")


COMMANDS = dict(
    prices=cmd_prices, predict=cmd_predict, run=cmd_run, replay=cmd_replay, analyze=cmd_analyze
)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=COMMANDS)
    p.add_argument("--project", default=os.getenv("DIAL_PROJECT"), help="read-only repo project/")
    p.add_argument("--smoke", choices=("a", "b"))
    args = p.parse_args(argv)
    if args.project is None:
        p.error("--project (or DIAL_PROJECT) is required")
    cfg = config(args.smoke)
    out = out_dir(cfg)
    torch.set_num_threads(cfg["mps_host_threads"])
    log_event(
        out,
        command=args.command,
        event="begin",
        environment=environment(),
        code_sha256=sha256(__file__),
    )
    start = clock()
    try:
        COMMANDS[args.command](cfg, args.project, out)
    except BaseException as e:
        log_event(
            out,
            command=args.command,
            event="error",
            error=type(e).__name__,
            message=scrub(e),
            elapsed_s=(clock() - start) / 1e9,
        )
        raise
    log_event(out, command=args.command, event="end", elapsed_s=(clock() - start) / 1e9)


if __name__ == "__main__":
    main()
