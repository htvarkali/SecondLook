"""Development analysis: does an early warning lower the cost of reaching a solved XOR run by restarting?

Trains the frozen pilot predictor on Claude's 1,000 XOR starts (R=1, lr=1, first start dropped because Codex
shares it). Scores Codex's 200 starts. Threshold and timeout are chosen on 100 runs and priced on the other
100, over 300 random splits. Cost = gradient evaluations; one exact 9x9 Hessian is ASSUMED to cost 18.
Run from the repository root: python3 src/restart_value.py
"""
import csv, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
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

def main():
    H = hits(); assert (H == NEVER).sum() == 33
    L, G, E, F, _, _ = pilot.run(1, 1); y = (F >= .01).astype(int)[1:]
    R = list(csv.DictReader(open(ROOT/"data/codex_xor_200_seeds.csv")))
    col = lambda k: np.array([float(r[k]) for r in R]).reshape(200, 101)
    Lc, Gc, Ec = col("loss"), col("grad_norm"), np.stack([col(f"eig_{i}") for i in range(1, 10)], 2)
    pol = {"timeout only": (np.array([np.minimum(H, c) for c in CUTS]), np.array([H <= c for c in CUTS]))}
    eleven = lambda T: [int(x) for x in np.linspace(0, T, 11)]
    for name, steps, curv in (("loss+gradient to step 100", eleven(100), 0), ("loss+gradient to step 500", eleven(500), 0),
                              ("loss+gradient to step 1000", eleven(1000), 0), ("curvature once at step 100", [100], 1),
                              ("curvature 11 times to step 100", eleven(100), 1)):
        m = RandomForestClassifier(400, min_samples_leaf=3, n_jobs=-1, random_state=0).fit(feat(L[1:], G[1:], E[1:], steps, curv), y)
        p = m.predict_proba(feat(Lc, Gc, Ec, steps, curv))[:, 1]; cost, ok = [], []
        for q in np.r_[np.quantile(p, np.linspace(.2, .98, 40)), 2]:
            for c in CUTS:
                cost.append(np.where(p >= q, max(steps), np.minimum(H, c)) + HESS*len(steps)*curv); ok.append((p < q) & (H <= c))
        pol[name] = np.array(cost), np.array(ok)
    rng = np.random.default_rng(8); res = {k: [] for k in pol}
    for _ in range(300):
        i = rng.permutation(200); a, b = i[:100], i[100:]
        for k, (co, ok) in pol.items():
            j = np.argmin(co[:, a].mean(1)/np.maximum(ok[:, a].mean(1), 1e-9)); res[k].append(co[j, b].mean()/ok[j, b].mean())
    ref = np.array(res["timeout only"]); rows = []
    for k, v in res.items():
        v = np.array(v); rows.append(dict(policy=k, mean_cost_per_solved_run=round(v.mean()), percent_change_vs_timeout=round(100*(v/ref-1).mean(), 1),
                                          share_of_splits_cheaper=round((v < ref).mean(), 3)))
        print(rows[-1])
    solved = H < NEVER
    rows.append(dict(policy="perfect warning at step 100 (ceiling)", mean_cost_per_solved_run=round(np.where(solved, H, 100).mean()/solved.mean()), percent_change_vs_timeout="", share_of_splits_cheaper="")); print(rows[-1])
    with open(ROOT/"results/restart_value.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)

if __name__ == "__main__": main()
