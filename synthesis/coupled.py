"""Small exact-form LP for randomized grids, with synthetic examples only."""

from itertools import combinations
from math import factorial, prod

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def histograms(m, k):
    """All weak compositions of m into k ordered cells."""
    if k == 1:
        yield (m,)
    else:
        for n in range(m + 1):
            for tail in histograms(m - n, k - 1):
                yield (n,) + tail


def weight(counts, q):
    return factorial(sum(counts)) * prod(
        prob**n / factorial(n) for prob, n in zip(q, counts, strict=True)
    )


def solve(q, training, checks, m, alpha, *, recovery=True):
    """Return the optimal ratio and skip marginals indexed by calibration counts.

    The final entry in q and training represents no hit through the horizon.
    This enumerates all histograms, including those with zero working mass.
    """
    q, training, checks = (np.asarray(a, dtype=float) for a in (q, training, checks))
    d = len(checks)
    if (
        not d
        or q.shape != (d + 1,)
        or training.shape != q.shape
        or checks.ndim != 1
        or not isinstance(m, int)
        or m < 0
        or not 0 <= alpha < 1
        or not np.isfinite(np.r_[q, training, checks]).all()
        or min(q) < 0
        or abs(sum(q) - 1) > 1e-12
        or sum(q[:-1]) <= 0
        or training[0] < 0
        or min(np.diff(training)) < 0
        or min(checks) < 0
    ):
        raise ValueError("Invalid grid, costs, calibration size, risk or first-hit law")

    # Variable 0 is the reciprocal of expected detections. Each block then
    # contains scaled skip marginals followed by pairwise positive parts.
    survival = np.cumsum(q[::-1])[::-1][:-1]
    loss = q[:-1] * (training[-1] - training[:-1]) if recovery else 0
    objective = [q @ training + survival @ checks]
    detections = [sum(q[:-1])]
    offsets, risk = {}, {}
    rows = []
    for counts in histograms(m, d + 1):
        w = weight(counts, q)
        start = offsets[counts] = len(objective)
        objective.extend(w * (loss - survival * checks))
        detections.extend(-w * q[:-1])
        for j in range(d):
            rows.append({start + j: 1, 0: -1})
            h = list(counts)
            h[j] += 1
            row = risk.setdefault(tuple(h), {0: -alpha * sum(h[:-1])})
            row[start + j] = h[j]
        if recovery:
            for i, j in combinations(range(d), 2):
                rows.append({start + i: 1, start + j: -1, len(objective): -1})
                objective.append(w * q[i] * checks[j])
                detections.append(0)
    rows.extend(risk.values())
    r, c, values = zip(*((r, c, v) for r, row in enumerate(rows) for c, v in row.items()))
    matrix = coo_matrix((values, (r, c)), shape=(len(rows), len(objective)))
    lp = linprog(
        objective,
        A_ub=matrix,
        b_ub=np.zeros(len(rows)),
        A_eq=[detections],
        b_eq=[1],
        method="highs",
    )
    if not lp.success:
        raise RuntimeError(lp.message)
    policy = {h: np.clip(lp.x[s : s + d] / lp.x[0], 0, 1) for h, s in offsets.items()}
    return lp.fun, policy


def evaluate(q, training, checks, policy, *, independent=False, recovery=True):
    """Compute the ratio of expectations and conditional miss rate under iid q."""
    total = misses = 0.0
    for counts, p in policy.items():
        w = weight(counts, q)
        total += w * sum(prob * cost for prob, cost in zip(q, training, strict=True))
        for j, price in enumerate(checks):
            misses += w * q[j] * p[j]
            total += w * price * sum(q[j:]) * (1 - p[j])
            if recovery:
                total += w * q[j] * p[j] * (training[-1] - training[j])
                for i in range(j):
                    both = p[i] * (1 - p[j]) if independent else max(p[i] - p[j], 0)
                    total += w * price * q[i] * both
    hit = sum(q[:-1])
    return total / (hit - misses), misses / hit


def report():
    print(r"""# When should a randomized validation grid skip nothing?

**Synthetic calculation only.** We optimize deployment cost per verified hit under a specified first-hit law. The risk constraint holds across exchangeable starts. Cost optimality depends on that working law, prices and the continuation model. Calibration costs are excluded. There is no estimate of elapsed time or speedup on a real workload.

## Risk and continuation

Let $T$ denote the first successful full check on an unmodified trajectory, with $d$ possible steps and one extra category for no hit. Draw a schedule before the new run using only the histogram $C$ of $m$ calibration outcomes and fresh randomness. Write $p_{Cj}$ for its probability of skipping step $j$. Stop only on a verified hit. Assume that observation leaves training unchanged.

For every histogram $H$ of size $m+1$, impose

$$
\sum_{j\le d:\,h_j>0}h_j p_{H-e_j,j}\le \alpha\sum_{j\le d}h_j.
$$

Given $H$, exchangeability makes each of its entries equally likely to be the test start. Dividing by the number of hits gives the conditional miss bound whenever a hit is possible. Averaging over histograms conditional on a hit proves sufficiency. A uniformly permuted fixed multiset proves necessity. This controls first-hit omission given a hit, averaged over calibration and the new start. It gives no guarantee for a particular observed $C$.

For the objective only, take starts iid with first-hit probabilities $q$ including no hit. Charge nonnegative check prices $c_j$ and nondecreasing cumulative training costs $a_i$, with $a_*$ at the horizon. After a missed first hit, a path with no later hit simultaneously maximizes cost and minimizes detections. This continuation is attainable if first hits can be transient. The resulting worst-case ratio uses the following conditional expectations, suppressing $C$ and writing $S_j=P(T\ge j)$ with no hit included.

$$
D_C=\sum_{i=1}^d q_i(1-p_i),\qquad
A_C=a_*-\sum_{i=1}^d q_i(1-p_i)(a_*-a_i).
$$

## One uniform draw suffices

A check at $j$ occurs if scheduled and either the first hit has yet to occur (including $T=j$) or an earlier first hit was skipped. For $i<j$, the probability of skipping $i$ and checking $j$ is at least $(p_i-p_j)_+$ by subtraction. A single independent uniform draw $U$ per schedule, skipping each $j$ exactly when $U<p_j$, attains every lower bound at once. It preserves risk, training cost and verified hits. The minimum expected validation cost at these marginals is therefore

$$
V_C=\sum_{j=1}^d c_j\left[(1-p_j)S_j+\sum_{i<j}q_i(p_i-p_j)_+\right].
$$

Minimize $E[A_C+V_C]/E[D_C]$ over the multinomial distribution of $C$. For positive hit mass and $0\le\alpha<1$, the denominator is at least $(1-\alpha)P(T\le d)>0$. Apply the Charnes–Cooper transformation with $t=1/E[D_C]$, $x_{Cj}=tp_{Cj}$. Scale all constants by $t$, set the scaled detection expectation to one, impose $0\le x_{Cj}\le t$, and replace each scaled positive part by a nonnegative variable at least $x_{Ci}-x_{Cj}$. Its coefficient is nonnegative, so minimizing the scaled cost is exact. This uses $d+\binom d2$ variables per histogram plus one shared scale. Enumerating $\binom{m+d}d$ histograms limits this implementation to small grids.

## A reversal from charging recovery

Take three calibration starts, a 20% conditional risk ceiling, $q=(0.10,0.15,0.50,0.25)$, unit check prices and training costs $k(1,2,3,4)$ including the horizon. The optimistic model stops billing at the first hit even when skipped, still losing the detection. The next column bills that same policy through the horizon after a miss. Independent coins use the charged optimum's marginals with fresh draws at each step. All cost columns are expected units per verified hit.

| k | Check all | Optimistic prediction | Optimistic policy charged | Charged optimum | Independent coins | Charged optimum miss given hit |
|---:|---:|---:|---:|---:|---:|---:|""")
    for k in (0.25, 0.5, 1):
        args = [0.1, 0.15, 0.5, 0.25], np.arange(1, 5) * k, [1] * 3
        optimum, p = solve(*args, 3, 0.2)
        optimistic, other = solve(*args, 3, 0.2, recovery=False)
        full = evaluate(*args, {h: np.zeros(3) for h in p})[0]
        charged, miss = evaluate(*args, other)
        coins = evaluate(*args, p, independent=True)[0]
        risk = evaluate(*args, p)[1]
        if k == 0.5:
            middle_miss = miss
        print(
            f"| {k} | {full:.5f} | {optimistic:.5f} | {charged:.5f} | {optimum:.5f} "
            f"| {coins:.5f} | {risk:.3%} |"
        )
    print(f"""
At $k=0.25$, coupling saves checks at fixed risk. At $k=0.5$, the optimistic policy misses {middle_miss:.3%} of hits. Charging recovery makes the optimizer retain every second and third check. At $k=1$, the optimistic policy looks cheaper than checking everything but costs more when run to the horizon.

There is a direct certificate for the last row. Subtract 7.4 times expected detections from expected total cost. Checking everything gives zero. The coefficients of the three skip probabilities before adding the nonnegative pair terms are $q_i(4-i+7.4)-S_i$, respectively 0.04, 0.51 and 3.45. Every positive skip probability increases this difference on its histogram. Since all histograms have positive working mass, checking everything is uniquely optimal.

[Independent tests](test_coupled.py) enumerate ordered calibration samples and all check masks. At the compact LP's ratio $r$, a second LP minimizes expected cost minus $r$ times expected detections over mask probabilities. A minimum of zero certifies the same optimum numerically. Both billing conventions are tested on 40 small instances each, including zero-probability categories.""")


if __name__ == "__main__":
    report()
