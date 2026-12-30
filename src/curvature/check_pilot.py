"""Post-hoc stress test. Replays existing XOR starts, never generates a new training set."""
import argparse
import csv
import importlib.util
from collections import Counter, defaultdict
from pathlib import Path
from paths import REPO, RESULTS
import numpy as np

from directions import lowest_two

EPS = (0.001, 0.01, 0.1)
HORIZONS = (0, 1, 10, 50, 100, 300, 500, 700)
DIRECTIONS = ("lowest", "second", "random", "gradient")
FORKS = (100, 300)
TOL = 1e-12  # absolute change in averaged loss


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (RESULTS / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_rates(repo):
    table = defaultdict(dict)
    for r in read_csv(repo / "data/claude_xor_12000_runs.csv"):
        key = int(r["init_range"]), int(r["seed"])
        lr = float(r["lr"])
        assert lr not in table[key]
        assert int(r["failed"]) == (float(r["final_loss"]) >= 0.01)
        table[key][lr] = (int(r["failed"]), float(r["loss_0"]), float(r["grad_0"]))
    out = []
    for radius in (1, 2, 4):
        patterns = Counter()
        for i in range(1000):
            runs = table[radius, i]
            assert set(runs) == {0.5, 1., 2., 5.}
            assert len({v[1:] for v in runs.values()}) == 1
            patterns[tuple(runs[lr][0] for lr in sorted(runs))] += 1
        out.append(dict(radius=radius, starts=sum(patterns.values()),
                        always_miss=patterns[1, 1, 1, 1], always_succeed=patterns[0, 0, 0, 0],
                        changes=sum(n for k, n in patterns.items() if len(set(k)) > 1)))
    save("learning_rates.csv", out)


def pilot(repo):
    # Use the original NumPy implementation from the research repository.
    spec = importlib.util.spec_from_file_location("gen", repo / "src/gen.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    net = gen.Net(2, 2)
    records = read_csv(repo / "data/codex_xor_200_seeds.csv")
    base = {(int(r["seed"]), int(r["step"])): r for r in records}
    assert len(base) == len(records) == 20200
    weights = np.array([np.random.default_rng(i).uniform(-1, 1, 9) for i in range(200)])
    # Reference flags are used solely for descriptive subgroups after the fork.
    failed = np.array([float(base[i, 0]["final_loss"]) >= .01 for i in range(200)])
    assert failed.sum() == 33
    result, records = [], []
    for step in range(max(FORKS)+1):
        if step in FORKS:
            vals, vec = lowest_two(net.hess(weights))
            logged = [[float(base[i, step][f"eig_{j}"]) for j in range(1, 10)]
                      for i in range(len(weights))]
            np.testing.assert_allclose(vals, logged, atol=1e-12, rtol=1e-10)
            for row, actual in zip(range(200), net.loss(weights)):
                assert abs(float(base[row, step]["loss"]) - actual) < 1e-12
            rand = np.random.default_rng(1729+step).normal(size=weights.shape)
            rand /= np.linalg.norm(rand, axis=1, keepdims=True)
            grad = net.grad(weights)
            grad /= np.linalg.norm(grad, axis=1, keepdims=True)
            dirs = np.array([vec[:, :, 0], vec[:, :, 1], rand, grad])
            for k, name in enumerate(DIRECTIONS):
                print("Forking", step, name, flush=True)
                run_branches(net, weights, step, dirs[k], name, failed, base, result, records)
        weights -= net.grad(weights)
    save("paired_effects.csv", result)
    save("per_start.csv", records)


def run_branches(net, weights, step, direction, name, failed, base, result, records):
    n = len(weights)
    offsets = [0.] + [s * r for r in EPS for s in (1, -1)]
    states = np.concatenate([weights + h*direction for h in offsets])
    for t in range(max(HORIZONS)+1):
        if t in HORIZONS:
            losses = net.loss(states).reshape(len(offsets), n)
            if (step+t) % 10 == 0:
                logged = [float(base[i, step+t]["loss"]) for i in range(n)]
                np.testing.assert_allclose(losses[0], logged, atol=1e-10, rtol=1e-9)
            effect = (losses[1::2] + losses[2::2])/2 - losses[0]
            if t == 0:
                initial = effect.copy()
                sign = losses[1::2] <= losses[2::2]
            for j, radius in enumerate(EPS):
                chosen = np.where(sign[j], losses[2*j+1], losses[2*j+2]) - losses[0]
                good = initial[j] < -TOL
                worse, better = effect[j] > TOL, effect[j] < -TOL
                both_worse = (losses[2*j+1] > losses[0]+TOL) & (losses[2*j+2] > losses[0]+TOL)
                both_better = (losses[2*j+1] < losses[0]-TOL) & (losses[2*j+2] < losses[0]-TOL)
                result.append(dict(step=step, direction=name, radius=radius, horizon=t, n=n,
                    initially_helped=int(good.sum()), helped_now=int(better.sum()),
                    harmed_now=int(worse.sum()), flipped_to_harm=int((good & worse).sum()),
                    harmed_both_signs=int(both_worse.sum()), helped_both_signs=int(both_better.sum()),
                    initially_helped_among_misses=int((failed & good).sum()),
                    flipped_among_misses=int((failed & good & worse).sum()),
                    mean_effect=float(effect[j].mean()), median_effect=float(np.median(effect[j])),
                    median_abs_effect=float(np.median(abs(effect[j]))),
                    greedy_worse=int((chosen>TOL).sum()), greedy_better=int((chosen < -TOL).sum()),
                    greedy_worse_001=int((chosen > .001).sum()),
                    greedy_better_001=int((chosen < -.001).sum()),
                    greedy_mean=float(chosen.mean()), greedy_median=float(np.median(chosen)),
                    greedy_hit=int((losses[0]+chosen < .01).sum()), ref_hit=int((losses[0]<.01).sum())))
                if t in (0, 100, 300, 700):
                    for i in range(n):
                        records.append(dict(seed=i, step=step, direction=name, radius=radius,
                            horizon=t, original_missed=int(failed[i]), reference=losses[0, i],
                            plus=losses[2*j+1, i], minus=losses[2*j+2, i], mean_delta=effect[j, i]))
        if t < max(HORIZONS):
            states -= net.grad(states)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, nargs="?", default=REPO, help="Path to the project checkout")
    repo = parser.parse_args().repo
    check_rates(repo)
    pilot(repo)
