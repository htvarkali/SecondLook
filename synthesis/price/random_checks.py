"""Theorems 1 and 2 on random finite problems, by exact linear programs.

`python -B random_checks.py SEED [SEED ...] [--seconds S] [--random-first]`

A problem has states with a prior, nested observations, decisions that are right or wrong per
state and a cap per state on wrong stops. Every look costs the same. Checked, with a FIXED
first look (or list): committed critical price <= G, ordered-quitting and jumping critical price
<= U_d(s0, s_d) G. The same ratios when a coin may choose the look are reported; they count as
violations only with --random-first."""
import argparse
import sys
import time
from itertools import combinations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from price import U_d

TOLERANCE = 1e-6


class Problem:
    """P[state, leaf]; views[i][leaf] is the node seen at look i; right[state, decision]."""

    def __init__(self, prior, P, views, right, caps):
        self.prior, self.right, self.caps, self.views = prior, right, caps, views
        self.nodes = [int(v.max()) + 1 for v in views]
        self.mass = [np.array([np.bincount(v, row, n) for row in P])
                     for v, n in zip(views, self.nodes)]
        self.g = None

    def parent(self, h, i):
        """node at look h of every node at look i."""
        out = np.zeros(self.nodes[i], int)
        out[self.views[i]] = self.views[h]
        return out

    def single(self, i):
        """largest correct-stop probability with look i only; i=None: a coin alone."""
        mass = self.mass[0].sum(1, keepdims=True) if i is None else self.mass[i]
        n, A = mass.shape[1], self.right.shape[1]
        good = -np.einsum("k,kv,ka->va", self.prior, mass, self.right).ravel()
        wrong = np.einsum("kv,ka->kva", mass, ~self.right).reshape(len(mass), n * A)
        once = np.kron(np.eye(n), np.ones(A))
        z = linprog(good, np.vstack([wrong, once]), np.r_[self.caps, np.ones(n)])
        return -z.fun


def program(q, routes, kind):
    """max savings/looks, where a coin may choose among `routes` (tuples of allowed looks).
    'committed' goes to the next look of its route unless it stops; 'ordered' to the next or
    completes; 'jump' to any later look or completes."""
    committed = kind == "committed"
    g, A = q.g, q.right.shape[1]
    wrong_mass = [(q.prior[:, None, None] * q.mass[i][:, :, None]
                   * ~q.right[:, None, :]).sum(0) for i in range(len(g))]
    savings, looks, rows = [], [], []
    risk = [{} for _ in q.prior]

    def variable(save=0.0, look=0.0):
        savings.append(save)
        looks.append(look)
        return len(savings) - 1

    roots = []
    for route in routes:
        root = variable(look=1.0)
        roots.append(root)
        # (position in route, incoming variable of every node at that look)
        stack = [(0, np.full(q.nodes[route[0]], root))]
        while stack:
            at, inflow = stack.pop()
            i = route[at]
            later = range(at + 1, len(route) if kind == "jump" else min(at + 2, len(route)))
            total = q.prior @ q.mass[i]
            out = [{int(inflow[v]): -1.0} for v in range(q.nodes[i])]
            for v in range(q.nodes[i]):
                for a in range(A):
                    good = q.prior @ (q.mass[i][:, v] * q.right[:, a])
                    extra = wrong_mass[i][v, a] * (len(route) - 1 - at) if committed else 0
                    s = variable(g[i] * good, extra)
                    out[v][s] = 1.0
                    for k in range(len(q.prior)):
                        if not q.right[k, a]:
                            risk[k][s] = q.mass[i][k, v]
            for to in later:
                move = np.array([variable(look=total[v]) for v in range(q.nodes[i])])
                for v in range(q.nodes[i]):
                    out[v][int(move[v])] = 1.0
                stack.append((to, move[q.parent(i, route[to])]))
            rows += out
            if committed and at < len(route) - 1:       # no early completion
                rows += [{j: -x for j, x in row.items()} for row in out]
    for k, row in enumerate(risk):
        rows.append({**row, **{r: -q.caps[k] for r in roots}})
    data = [x for row in rows for x in row.values()]
    where = ([i for i, row in enumerate(rows) for _ in row], [j for row in rows for j in row])
    matrix = csr_matrix((data, where), (len(rows), len(savings)))
    z = linprog(-np.array(savings), matrix, np.zeros(len(rows)),
                np.array([looks]), [1.0], method="highs",
                options={"primal_feasibility_tolerance": 1e-9,
                         "dual_feasibility_tolerance": 1e-9})
    if z.status:
        raise RuntimeError(z.message)
    return -z.fun


def critical(q, kind, random_first):
    """exact critical price of one class, with a fixed or a coin-chosen first look (or list)."""
    d = len(q.g)
    if kind == "committed":
        routes = [c for z in range(1, d + 1) for c in combinations(range(d), z)]
    else:
        routes = [tuple(range(f, d)) for f in range(d)]
    if random_first:
        return program(q, routes, kind)
    return max(program(q, [r], kind) for r in routes)

# ---------------------------------------------------------------- random problems

def random_tree(rng, d, branching):
    """leaf -> node maps of a random nested tree of depth d."""
    levels, n = [], 1
    for _ in range(d):
        parent = np.repeat(np.arange(n), rng.integers(1, branching + 1, size=n))
        levels.append(parent)
        n = len(parent)
    views, current = [None] * d, np.arange(n)
    for i in range(d - 1, -1, -1):
        views[i], current = current, levels[i][current]
    return views, n


def one_sided(rng):
    """states: threshold (never occurs), failing, passing; the one decision is rejection."""
    d = int(rng.integers(2, 4))
    k = 2 if d == 3 else int(rng.integers(2, 4))
    size = k**d
    views = [np.arange(size) // k**(d - 1 - i) for i in range(d)]
    sparse = rng.random() < 0.6

    def draw():
        p = rng.dirichlet(np.ones(size) * rng.choice([0.15, 0.4, 1.0]))
        if sparse:
            p = np.where(rng.random(size) < 0.35, 0, p)
        return p / p.sum() if p.sum() > 0 else np.full(size, 1 / size)

    T, w, other = draw(), draw(), draw()
    if rng.random() < 0.6:                       # same first look, to favour gating
        first = lambda p: p.reshape(k, -1).sum(1)
        w = w * np.repeat(first(T) / np.where(first(w) > 0, first(w), 1), size // k)
        w = w / w.sum() if w.sum() > 0 else T
    if rng.random() < 0.5:
        other = T
    a, phi = rng.choice([0.01, 0.05, 0.2]), rng.choice([1.0, 0.6, 0.2])
    return Problem(np.array([0, phi, 1 - phi]), np.array([T, w, other]), views,
                   np.array([[False], [True], [False]]), np.array([a, 1.0, a]))


def several_states(rng):
    d, K, A = int(rng.integers(2, 4)), int(rng.integers(2, 4)), int(rng.integers(1, 3))
    views, leaves = random_tree(rng, d, 3)
    right = np.zeros((K, A), bool)
    for a in range(A):
        right[rng.integers(K), a] = True
    P = rng.dirichlet(np.ones(leaves) * rng.choice([0.15, 0.5]), size=K)
    return Problem(rng.dirichlet(np.ones(K)), P, views, right,
                   rng.choice([0.01, 0.05, 0.2], size=K))


def evaluate(q, rng):
    """ratios to the bounds, or None for a degenerate problem."""
    d = len(q.views)
    s0 = q.single(None)
    s = np.array([q.single(i) for i in range(d)])
    if s0 < 1e-6:
        return None
    q.g = 1 / s
    if rng.random() < 0.3:
        q.g = q.g * rng.uniform(0.6, 1, d)
    elif rng.random() < 0.15:
        q.g = np.sort(rng.random(d))[::-1]
    G = float(max(q.g * s))
    bound = {"committed": G, "ordered": None, "jump": None}
    bound["ordered"] = bound["jump"] = G * U_d(s0, max(s[-1], s0 * (1 + 1e-9)), d)
    return {(kind, coin): critical(q, kind, coin) / bound[kind]
            for kind in bound for coin in (False, True)}


def coin_example():
    """Two looks, G=1: a blind-ish look and a risk-free rare flag. A coin choosing the single
    look, with risk moved to the first, beats both."""
    a, hi, flag = 1e-4, 1e-2, 0.1
    # leaves (hi?, flag?): states threshold and failing
    T = np.array([1 - 10 * a, 0, 10 * a, 0])
    fail = np.outer([1 - hi, hi], [1 - flag, flag]).ravel()
    views = [np.array([0, 0, 1, 1]), np.arange(4)]
    q = Problem(np.array([0.0, 1.0]), np.array([T, fail]), views,
                np.array([[False], [True]]), np.array([a, 1.0]))
    q.g = np.array([1 / q.single(0), 1 / q.single(1)])
    return critical(q, "committed", False), critical(q, "committed", True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("seeds", type=int, nargs="+")
    parser.add_argument("--seconds", type=float, default=45.0, help="total budget")
    parser.add_argument("--random-first", action="store_true",
                        help="also treat a coin-chosen first look as covered by the theorems")
    args = parser.parse_args(argv)
    violations = 0
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        end = time.time() + args.seconds / len(args.seeds)
        count, worst, over = 0, {}, {}
        while time.time() < end or not count:
            make = one_sided if count % 2 else several_states
            ratios = evaluate(make(rng), rng)
            if ratios is None:
                continue
            count += 1
            for key, ratio in ratios.items():
                worst[key] = max(worst.get(key, 0), ratio)
                over[key] = over.get(key, 0) + (ratio > 1 + TOLERANCE)
        violations += sum(n for (_, coin), n in over.items() if args.random_first or not coin)
        print(f"seed {seed}: {count} problems")
        for kind, coin in worst:
            how = "coin chooses" if coin else "fixed"
            print(f"  {kind:9s} {how:12s}: largest ratio to bound {worst[kind, coin]:.6f}, "
                  f"above it {over[kind, coin]}")
    fixed, coin = coin_example()
    print(f"example, committed critical price over G: fixed {fixed:.6f}, coin chooses {coin:.6f}")
    violations += args.random_first and coin > 1 + TOLERANCE
    print("violations:", violations)
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
