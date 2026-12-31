"""Break-even prices for paid looks. `python -B price.py` prints the theory diagnostics.

Two readings of "private coins" matter. With a FIXED first look (or fixed list) no coin chooses
which looks are taken. With a RANDOM first look a coin may choose, and risk can then be moved
between the choices. Both are printed where they differ.
"""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import comb, erfc, isqrt, log, pi, sqrt

import numpy as np
from scipy.special import gammaln, lambertw
from scipy.stats import norm

# ---------------------------------------------------------------- Theorems 2 and 3

def ratio_d(a, S, d):
    """(1+(d-1)(1-(a/S)^(1/(d-1)))) / (1+S-a)."""
    return (1 + (d - 1) * (1 - (a / S) ** (1 / (d - 1)))) / (1 + S - a)


def U_d(a, b, d):
    """max of ratio_d over a <= S <= b (grid with two refinements)."""
    lo, hi = a, b
    for _ in range(3):
        S = np.geomspace(lo, hi, 2001)
        v = ratio_d(a, S, d)
        i = int(v.argmax())
        lo, hi = S[max(i - 1, 0)], S[min(i + 1, 2000)]
    return float(v[i])


def U(a, b=1.0):
    """max (1+ln(S/a))/(1+S-a) on [a,b]: y/(1-a), y=W(1/a-1), if (1-a)/y <= b, else at S=b."""
    if not 0 < a <= b <= 1:
        raise ValueError("Expected 0 < a <= b <= 1")
    if a == b:
        return 1.0
    y = float(lambertw(1 / a - 1).real)
    return y / (1 - a) if (1 - a) / y <= b else (1 + log(b / a)) / (1 + b - a)


def committed_value(rho, a, b=1.0, d=None, points=3001):
    """V_d(rho) = 1-rho + max sum_{i=2}^m [1 - x_{i-1}/x_i - rho(1-x_{i-1})], m <= d,
    a = x_1 <= ... <= x_m <= b. d=None is the limit in d. Maximised over a geometric grid."""
    if rho == 0 and d is None:
        return 1 + log(b / a)
    x = np.geomspace(a, b, points)
    step = 1 - x[:, None] / x[None, :] - rho * (1 - x[:, None])
    step[np.tril_indices(points)] = -np.inf
    v = np.zeros(points)
    if d is None:
        for i in range(points - 2, -1, -1):
            v[i] = max(0.0, (step[i] + v).max())
    else:
        for _ in range(d - 1):
            v = np.maximum(0, (step + v).max(1))
    return float(1 - rho + v[0])


def adaptive_bound(rho, a, b=1.0):
    """max over a <= S <= b of 1+ln(S/a) - rho(1+S-a); the maximiser is 1/rho clipped."""
    S = b if rho * b <= 1 else max(a, 1 / rho)
    return 1 + log(S / a) - rho * (1 + S - a)


def growth_rate(rho):
    """kappa solving kappa(1-ln kappa) = 1-rho."""
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mid * (1 - log(mid)) < 1 - rho else (lo, mid)
    return lo


def regret_constant():
    """sqrt(2m) * integral of min(1, exp(-2 m e^2)) with the bound used only below 1/2."""
    u = sqrt(log(2))
    return u + sqrt(pi) / 2 * erfc(u)

# ---------------------------------------------------------------- label example

def best_power(joint, cap):
    """Neyman-Pearson: joint = [(prob if failing, prob if borderline)], risk at most cap."""
    power = Fraction(0)
    for f, t in sorted(joint, key=lambda p: p[1] / p[0] if p[0] else Fraction(10**30)):
        if not f:
            break
        share = 1 if t <= cap else cap / t
        power += share * f
        cap -= share * t
        if share < 1:
            break
    return power


def label_example(a, b, Q):
    """Exact check of the label example. a/b = Q_1 <= ... <= Q_d, phi = b, g_i = 1/(b Q_i).
    Asserts that single looks have power Q_i; returns (borderline risk, critical price / G)."""
    d, alpha = len(Q), a / b
    assert Q[0] == alpha
    prob = {j: Q[j - 1] - Q[j - 2] for j in range(2, d + 1)}
    prob[0] = 1 - sum(prob.values())
    for i in range(1, d + 1):
        obs = {}
        for J, p in prob.items():                      # borderline pass, failing
            for fails in (True, False):
                seen = fails if 2 <= J <= i else None
                pair = obs.setdefault((J, seen), [Fraction(0), Fraction(0)])
                if seen is None or seen == fails:
                    pair[0 if fails else 1] += p
        # A clear pass shows J='*' only, which no failing candidate shows.
        assert best_power(list(obs.values()), alpha) == Q[i - 1]
    risk = prob[0] * alpha / (1 - Q[-1] + alpha)      # stop on J=0 with this chance
    savings = risk / Q[0] + sum(prob[j] / Q[j - 1] for j in range(2, d + 1))
    looks = 1 + b * sum(prob[j] for j in range(2, d + 1))
    return risk, savings / looks

# ---------------------------------------------------------------- finite panels

def log_choose(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def hypergeom(total, ones, draws, x):
    """P(x ones among `draws` items out of `total` holding `ones`), broadcasting."""
    x, ones = np.broadcast_arrays(np.asarray(x), np.asarray(ones))
    ok = (x >= 0) & (x <= ones) & (x <= draws) & (draws - x <= total - ones)
    safe = np.where(ok, x, 0)
    k = np.where(ok, ones, 0)
    zeros = np.where(ok, total - ones, draws)
    logp = log_choose(k, safe) + log_choose(zeros, draws - safe) - log_choose(total, draws)
    return np.where(ok, np.exp(np.where(ok, logp, 0)), 0.0)


def lower_tail_power(null, alt, alpha):
    """Level-exact randomised test rejecting small counts; null and alt are pmfs over counts."""
    cum = np.cumsum(null)
    j = int(np.searchsorted(cum, alpha))
    below = cum[j - 1] if j else 0.0
    return float(alt[:j].sum() + alt[j] * (alpha - below) / null[j])


def simplex(c, A, b):
    """max c.v with A v <= b, v >= 0, b >= 0, in exact arithmetic (Bland's rule)."""
    rows = [list(r) + [int(i == j) for j in range(len(A))] + [x]
            for i, (r, x) in enumerate(zip(A, b))]
    cost = [-x for x in c] + [0] * (len(A) + 1)
    basis = list(range(len(c), len(c) + len(A)))
    while True:
        enter = next((j for j, x in enumerate(cost[:-1]) if x < 0), None)
        if enter is None:
            return cost[-1]
        _, _, out = min((r[-1] / r[enter], basis[i], i)
                        for i, r in enumerate(rows) if r[enter] > 0)
        rows[out] = [x / rows[out][enter] for x in rows[out]]
        basis[out] = enter
        for i, r in enumerate(rows + [cost]):
            if i != out and r[enter]:
                r[:] = [x - r[enter] * y if y else x for x, y in zip(r, rows[out])]


def exact_critical(N, T, k, g, alpha, routes, committed=False):
    """Exact max savings/looks over all screens with one failing count k and risk at most alpha
    at EVERY count K >= T. routes: tuples of allowed looks; a coin may choose among them.
    Variables: stop[n,x] and go[n,x,m] <= reach[n,x], the chance the screen is at (n,x).
    committed: from each look reject or go on to the next, never complete early."""
    def p(K, n, x):
        return Fraction(comb(n, x) * comb(N - n, K - x), comb(N, K)) if 0 <= K - x else 0

    cols = []                                   # (route, look, seen, target or None for stop)
    for r, route in enumerate(routes):
        for i, n in enumerate(route):
            later = route[i + 1:i + 2] if committed else route[i + 1:]
            cols += [(r, n, x, m) for x in range(n + 1) for m in (None, *later)]
        cols.append((r, 0, 0, None))            # weight of starting this route
    index = {c: j for j, c in enumerate(cols)}

    def reach(r, m, y):
        row = [Fraction(0)] * len(cols)
        if m == routes[r][0]:
            row[index[r, 0, 0, None]] = Fraction(1)
        for (q, n, x, to), j in index.items():
            if q == r and to == m and x <= y <= x + m - n:
                row[j] = Fraction(comb(n, x) * comb(m - n, y - x), comb(m, y))
        return row

    A, b = [], []
    for r, route in enumerate(routes):
        for n in route:
            for x in range(n + 1):
                row = [-v for v in reach(r, n, x)]
                for (q, m, y, _), j in index.items():
                    if (q, m, y) == (r, n, x):
                        row[j] += 1
                A.append(row), b.append(0)
                if committed and n != route[-1]:
                    A.append([-v for v in row]), b.append(0)
    savings, looks = [0] * len(cols), [0] * len(cols)
    for (r, n, x, to), j in index.items():
        if n == 0:
            looks[j] = 1
        elif to is None:
            savings[j] = g[n] * p(k, n, x)
        else:
            looks[j] = p(k, n, x)
    for K in range(T, N + 1):
        row = [p(K, n, x) if n and to is None else 0 for r, n, x, to in cols]
        A.append([v - (alpha if n == 0 else 0) for v, (_, n, _, _) in zip(row, cols)])
        b.append(0)
    A.append(looks), b.append(1)
    return simplex(savings, A, b)


def n16_example():
    """The N=16 instance: exact critical prices with and without a coin choosing the looks."""
    looks = (1, 2, 4)
    g = {1: Fraction(500), 2: Fraction(5000, 51), 4: Fraction(2500, 129)}

    def value(routes, committed=False):
        return exact_critical(16, 15, 14, g, Fraction(1, 1000), routes, committed)

    lists = [c for z in (1, 2, 3) for c in combinations(looks, z)]
    jumps = [looks[i:] for i in range(3)]
    return {"single": [value([(n,)]) for n in looks],
            ("committed", False): max(value([c], True) for c in lists),
            ("committed", True): value(lists, True),
            ("adaptive", False): max(value([c]) for c in jumps),
            ("adaptive", True): value(jumps)}

# ---------------------------------------------------------------- Proposition 7

def family_two_looks(T, digits):
    """Exact ratio of the two-look screen to single looks, k=T-1, N=10^digits, alpha=T/N^2.
    Returns (ratio to best computed length, certified lower bound on ratio to all lengths)."""
    N, k = 10**digits, T - 1
    alpha = Fraction(T, N * N)

    def p(K, unseen, j):
        """P(j of the K correct items are among the unseen ones)."""
        if j < 0 or j > min(K, unseen) or K - j > N - unseen:
            return Fraction(0)
        return Fraction(comb_big(unseen, j) * comb_big(N - unseen, K - j), comb_big(N, K))

    lo, hi = T, N                                   # most unseen items with blind risk <= alpha
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if p(T, mid, T) <= alpha else (lo, mid - 1)
    m = lo
    assert all(p(K, m, K) <= alpha for K in (T, T + 1, T + 2, 2 * T))
    first = Fraction(m, N) * p(k, m, k)             # reject: nothing correct seen
    again = sum(p(k, m, j) for j in range(1, k))    # some, not all, correct items unseen
    # second look (one unseen) rejects iff the last item is correct under k
    second = Fraction(1, N) * (Fraction(k, N) - p(k, m, k) * Fraction(k, m))
    value = (first + second) / (1 + again)

    def single(unseen):
        left, power = alpha, Fraction(0)
        for j in range(min(k, unseen), -1, -1):
            f, t = p(k, unseen, j), p(T, unseen, j + T - k)
            if t > left:
                power += f * left / t
                break
            power, left = power + f, left - t
        return Fraction(unseen, N) * power

    values = {x: single(x) for x in {*range(1, 200), m, m + 1, N - 1}}
    computed = max(values.values())
    # power falls with more unseen items and saving is u/N, so on [x,y]: G(u) <= G(x)*y/x.
    # Split intervals until that bound is within 0.1% of the computed maximum.
    certified, todo = computed, [(199, N)]
    while todo:
        x, y = todo.pop()
        if x not in values:
            values[x] = single(x)
        computed = max(computed, values[x])
        bound = values[x] * Fraction(y, x)
        if bound > computed * Fraction(1001, 1000) and y - x > 1:
            mid = x + max(1, min((y - x) // 2, isqrt(x * y) - x))
            todo += [(mid, y), (x, mid)]
        else:
            certified = max(certified, bound)
    return value / computed, value / max(certified, computed)


@lru_cache(None)
def comb_big(n, j):
    out = 1
    for i in range(j):
        out = out * (n - i) // (i + 1)
    return out

# ---------------------------------------------------------------- large panels

def G_curve(D, alpha):
    """max_x x Phi(D sqrt((1-x)/x) - z_alpha): returns (value, best unseen fraction)."""
    z = norm.isf(alpha)
    x = np.linspace(1e-5, 1 - 1e-5, 200001)
    v = x * norm.cdf(D * np.sqrt((1 - x) / x) - z)
    i = int(v.argmax())
    return float(v[i]), float(x[i])


def sufficient_price(D, alpha=0.01):
    """Phi(1)/(1+((z_alpha+1)/D)^2), the u=1 term of the second form of G."""
    return float(norm.cdf(1) / (1 + ((norm.isf(alpha) + 1) / D) ** 2))


class NormalLimit:
    """Looks at times t (seen fraction) for one failing level with shortfall D. The statistic is
    Z_t: threshold law a Brownian bridge, failing law the bridge minus D*t. successors(i) lists
    the looks reachable from look i."""

    def __init__(self, t, D, successors, q):
        x, w = np.polynomial.hermite_e.hermegauss(31)
        w = w / w.sum()
        sd = np.sqrt(t * (1 - t))
        self.z = [np.linspace(-D * s - 7 * r, -D * s + 7 * r, q) for s, r in zip(t, sd)]
        self.saving = 1 - t
        # likelihood ratio threshold/failing, then failing quadrature weights
        self.inverse = [np.exp(np.clip((z * D * s + (D * s) ** 2 / 2) / (s * (1 - s)), -600, 600))
                        for z, s in zip(self.z, t)]
        self.weight = []
        for z, s, r in zip(self.z, t, sd):
            f = norm.pdf(z, -D * s, r)
            trap = np.full(q, z[1] - z[0])
            trap[[0, -1]] /= 2
            self.weight.append(trap * f / (trap @ f))
        self.move = [{} for _ in t]
        row = np.repeat(np.arange(q), len(x)) * q
        for i, s in enumerate(t):
            for j in successors(i):
                u = t[j]
                mean = self.z[i] + (-D - self.z[i]) * (u - s) / (1 - s)
                spread = sqrt((u - s) * (1 - u) / (1 - s))
                pos = (mean[:, None] + spread * x - self.z[j][0]) / (self.z[j][1] - self.z[j][0])
                k = np.clip(pos.astype(int), 0, q - 2)
                f = np.clip(pos - k, 0, 1)
                flat = row + k.ravel()
                M = np.bincount(flat, ((1 - f) * w).ravel(), q * q)
                M += np.bincount(flat + 1, (f * w).ravel(), q * q)
                self.move[i][j] = M.reshape(q, q)

    def values(self, lam, price):
        """E[value from first look i] for each i (rows) and each multiplier in lam (columns)."""
        W, E = [None] * len(self.z), np.empty((len(self.z), len(lam)))
        for i in range(len(self.z) - 1, -1, -1):
            v = np.maximum(self.saving[i] - np.outer(self.inverse[i], lam), 0)
            for j, M in self.move[i].items():
                np.maximum(v, M @ W[j] - price, out=v)
            W[i], E[i] = v, self.weight[i] @ v
        return E


def least_over_lambda(curves, lo, hi, random_first, coarse=96, fine=16):
    """min_lam max_i (random first look) or max_i min_lam (fixed). curves(lam) has one row per
    first look. A coarse geometric grid, then fine grids around the rows that decide."""
    def rows(lam):
        h = curves(lam)
        return h.max(0)[None] if random_first else h

    lam = np.geomspace(lo, hi, coarse)
    h = rows(lam)
    best, at = h.min(1), lam[h.argmin(1)]
    refined = set()
    while int(best.argmax()) not in refined:
        new = [i for i in np.argsort(-best)[:3] if i not in refined]
        refined.update(new)
        width = lam[1] / lam[0]
        for _ in range(3):
            trial = np.concatenate([at[i] * np.geomspace(1 / width, width, fine) for i in new])
            h = rows(trial)
            better = h.min(1) < best
            best, at = np.where(better, h.min(1), best), np.where(better, trial[h.argmin(1)], at)
            width = width ** (2 / (fine - 1))
    return float(best.max())


def free_look_value(D, alpha, looks=120, q=401):
    """Value of unlimited free looks (looks-1 equally spaced times, continue or reject)."""
    t = np.arange(1, looks) / looks
    model = NormalLimit(t, D, lambda i: [i + 1] if i + 1 < len(t) else [], q)
    curves = lambda lam: model.values(lam, 0.0)[:1] + lam * alpha
    return least_over_lambda(curves, 1e-4, 3e3, False)


def adaptive_factor(D, alpha, m=36, q=241):
    """Critical price of jumping screens over the best single look, m looks, normal limit.
    Returns (factor with fixed first look, factor with random first look, best look G)."""
    z0 = norm.isf(alpha)
    top = 4.5 + 2 * max(0, log(z0 / D))
    t = 1 - 1 / (1 + np.exp(np.linspace(-3.2, top, m)))        # even in logit(unseen)
    G = float(max((1 - t) * norm.cdf(D * np.sqrt(t / (1 - t)) - z0)))
    model = NormalLimit(t, D, lambda i: range(i + 1, m), q)

    def factor(random_first):
        def H(price):
            curves = lambda lam: model.values(lam, price) + lam * alpha - price
            return least_over_lambda(curves, 1e-4, 50 / alpha, random_first)

        h0 = H(G)
        if h0 <= 2e-4 * G:
            return 1.0
        # H is convex decreasing in the price: secant steps from the left approach the root
        r0, r1 = G, 1.02 * G
        h1 = H(r1)
        for _ in range(12):
            if abs(h1) <= 2e-5 * G or h0 <= h1:
                break
            r0, r1, h0 = r1, r1 + h1 * (r1 - r0) / (h0 - h1), h1
            h1 = H(r1)
        return r1 / G

    return factor(False), factor(True), G

# ---------------------------------------------------------------- tables

def main():
    a = 0.01
    print("Theorem 2: U_d(a,b) and U(a,b) at b=1")
    for x in (0.05, 0.01, 0.001, 1e-6):
        print(f"  a={x:g}  U_2={U_d(x,1,2):.4f}  U_3={U_d(x,1,3):.4f}  U_11={U_d(x,1,11):.4f}"
              f"  U={U(x):.4f}  1+ln(1/a)={1+log(1/x):.3f}")
    print("\nPRICE Table 1 (a=1%, phi=1): price, V1 V2 V3 V5 Vlimit, adaptive bound, kappa")
    for rho in (0, 0.10, 0.25, 0.50, 0.75):
        row = [committed_value(rho, a, d=d) for d in (1, 2, 3, 5, None)]
        print(f"  {rho:4.2f}  " + " ".join(f"{v:.4f}" for v in row)
              + f"  {adaptive_bound(rho, a):.3f}  {growth_rate(rho):.3f}")
    print("\nLabel example, exact")
    for b, Q in ((Fraction(1), [1, 2, 4]), (Fraction(3, 5), [1, 3, 9, 27])):
        lo = Fraction(1, 100)
        risk, crit = label_example(lo, b, [lo / b * q for q in Q])
        S = lo * Q[-1]
        print(f"  a=1/100 b={b} d={len(Q)} S={S}: borderline risk {risk}, critical/G {crit}"
              f" = {float(crit):.6f}; U_d(a,S)={U_d(float(lo), float(S), len(Q)):.6f}")
    print(f"\nProposition 4: constant {regret_constant():.4f}/sqrt(2m)"
          f" = {regret_constant()/sqrt(2):.4f}/sqrt(m) (stated 1.045 and 0.74)")

    print("\nN=16, T=15, k=14, lengths 1,2,4, alpha=1/1000 (exact)")
    ex = n16_example()
    print("  single looks:", [str(v) for v in ex["single"]])
    for name in ("committed", "adaptive"):
        for coin in (False, True):
            v = ex[name, coin]
            how = "random" if coin else "fixed "
            print(f"  {name:9s} {how} first look: {v} = {float(v):.6f}")
    print("\nProposition 7: ratio (best computed length), certified lower bound, 2-1/T")
    for T, digits in ((4, 6), (8, 14), (20, 40)):
        r, c = family_two_looks(T, digits)
        print(f"  T={T:2d} N=1e{digits}: {float(r):.5f}  {float(c):.5f}  {2-1/T:.4f}")
    print(f"\nTheorem 8: upper factor 1+ln(N-1), e.g. N=6000: {1+log(5999):.3f}")

    print("\nLarge panels, alpha=1%: D, G, unseen, power, free looks, free/G, u=1 bound")
    for D in (1, 2, 4, 6, 8):
        G, x = G_curve(D, a)
        f = free_look_value(D, a)
        print(f"  {D}  {G:.4f}  {x:.3f}  {G/x:.3f}  {f:.4f}  {f/G:.3f}  {sufficient_price(D):.4f}")
    print(f"  u=1 rule: {norm.cdf(1):.4f} phi/(1+({norm.isf(a)+1:.3f}/D)^2)")

    print("\nGaussian grid approximation, 36 looks (fixed | pooled caps outside the theorem)")
    for alpha, peak in ((0.05, 0.55), (0.01, 0.36), (0.001, 0.14)):
        for D in (peak, 1, 2, 4):
            fixed, coin, G = adaptive_factor(D, alpha)
            print(f"  alpha={alpha:g} D={D}: {fixed:.4f} | {coin:.4f}   best look {G:.5f}",
                  flush=True)


if __name__ == "__main__":
    main()
