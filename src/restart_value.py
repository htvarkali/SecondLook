"""Development analysis: does an early warning lower the cost of reaching a solved XOR run by restarting?

Trains the frozen pilot predictor on Claude's 1,000 XOR starts (R=1, lr=1, first start dropped because Codex
shares it). Scores Codex's 200 starts. Threshold and timeout are chosen on 100 runs and priced on the other
100, over 300 random splits. Threshold candidates are quantiles of the tuning half's scores only.
Cost = gradient evaluations; one exact 9x9 Hessian is ASSUMED to cost 18. An attempt stops at its first
step below the loss target, which takes precedence over any warning, and pays only for Hessians computed
before that step. Needs scikit-learn to run (the functions and tests need only numpy).
Run from the repository root: python3 src/restart_value.py
"""
import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pilot
from gen import Net
ROOT = Path(__file__).resolve().parents[1]; NEVER = 10**9; HESS = 18
CUTS = np.arange(1000, 8001, 50)

def hits():
    """First step with loss below 0.01 for Codex's 200 starts."""
    net = Net(2, 2); P = np.stack([np.random.default_rng(i).uniform(-1, 1, 9) for i in range(200)])
    h = np.full(200, NEVER)
    for t in range(20001):
        h[(h == NEVER) & (net.loss(P) < .01)] = t
        P -= net.grad(P)
    return h

def feat(l, g, e, steps, curv):
    ix = [t//10 for t in steps]; a = [np.log(l[:, ix]), np.log(g[:, ix]+1e-12)]
    if curv: a += [e[:, ix][:, :, k] for k in (0, 1, -1)] + [e[:, ix].sum(2)]
    return np.concatenate(a, 1)

def attempts(p, H, qs, cuts, steps, curv):
    """Cost and success, shape (threshold, cutoff, start). A warning (p >= q) stops the attempt at max(steps)."""
    T = max(steps); cuts = np.asarray(cuts)
    warned = (p >= np.asarray(qs)[:, None, None]) & (H > T) & (cuts[:, None] >= T)
    checks = np.minimum(np.searchsorted(steps, H, "left"), np.searchsorted(steps, cuts, "right")[:, None])
    cost = np.where(warned, T, np.minimum(H, cuts[:, None])) + HESS*curv*checks
    return cost, ~warned & (H <= cuts[:, None])

def choose(p, H, steps, curv, idx):
    """Threshold and cutoff with the lowest cost per solved run on the starts in idx. p=None: timeout only."""
    if p is None: p, qs = np.zeros(len(H)), np.array([2.])
    else: qs = np.r_[np.quantile(p[idx], np.linspace(.2, .98, 40)), 2]
    cost, ok = attempts(p[idx], H[idx], qs, CUTS, steps, curv)
    score = cost.mean(2)/np.maximum(ok.mean(2), 1e-9)
    i, j = np.unravel_index(np.argmin(score), score.shape)
    return qs[i], CUTS[j]

def price(p, H, q, c, steps, curv, idx):
    """Cost per solved run of a frozen threshold and cutoff on the starts in idx."""
    if p is None: p = np.zeros(len(H))
    cost, ok = attempts(p[idx], H[idx], [q], [c], steps, curv)
    return cost.mean()/ok.mean()

def evaluate(pol, H, splits=300):
    rng = np.random.default_rng(8); res = {k: [] for k in pol}
    for _ in range(splits):
        i = rng.permutation(len(H)); a, b = i[:len(H)//2], i[len(H)//2:]
        for k, (p, steps, curv) in pol.items():
            res[k].append(price(p, H, *choose(p, H, steps, curv, a), steps, curv, b))
    return res

def main():
    from sklearn.ensemble import RandomForestClassifier
    H = hits(); assert (H == NEVER).sum() == 33
    L, G, E, F, _, _ = pilot.run(1, 1); y = (F >= .01).astype(int)[1:]
    R = list(csv.DictReader(open(ROOT/"data/codex_xor_200_seeds.csv")))
    col = lambda k: np.array([float(r[k]) for r in R]).reshape(200, 101)
    Lc, Gc, Ec = col("loss"), col("grad_norm"), np.stack([col(f"eig_{i}") for i in range(1, 10)], 2)
    pol = {"timeout only": (None, [0], 0)}
    eleven = lambda T: [int(x) for x in np.linspace(0, T, 11)]
    for name, steps, curv in (("loss+gradient to step 100", eleven(100), 0), ("loss+gradient to step 500", eleven(500), 0),
                              ("loss+gradient to step 1000", eleven(1000), 0), ("curvature once at step 100", [100], 1),
                              ("curvature 11 times to step 100", eleven(100), 1)):
        m = RandomForestClassifier(400, min_samples_leaf=3, n_jobs=-1, random_state=0).fit(feat(L[1:], G[1:], E[1:], steps, curv), y)
        pol[name] = m.predict_proba(feat(Lc, Gc, Ec, steps, curv))[:, 1], steps, curv
    res = evaluate(pol, H)
    ref = np.array(res["timeout only"]); rows = []
    for k, v in res.items():
        v = np.array(v); rows.append(dict(policy=k, mean_cost_per_solved_run=round(v.mean()), percent_change_vs_timeout=round(100*(v/ref-1).mean(), 1),
                                          share_of_splits_cheaper=round((v < ref).mean(), 3)))
        print(rows[-1])
    solved = H < NEVER
    rows.append(dict(policy="perfect failure warning at step 100 (comparator)", mean_cost_per_solved_run=round(np.where(solved, H, 100).mean()/solved.mean()), percent_change_vs_timeout="", share_of_splits_cheaper="")); print(rows[-1])
    with open(ROOT/"results/restart_value.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)

if __name__ == "__main__": main()
