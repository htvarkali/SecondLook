"""Check the original budget on the same pilot starts. No new seed sets."""
from pathlib import Path
from paths import REPO
import argparse
import importlib.util
import numpy as np

from directions import lowest_two
from check_pilot import read_csv, save, DIRECTIONS

def run(repo):
    spec = importlib.util.spec_from_file_location("gen", repo / "src/gen.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    net = gen.Net(2, 2)
    prior = read_csv(repo / "data/codex_xor_200_seeds.csv")
    truth = np.array([float(r["final_loss"]) for r in prior if int(r["step"]) == 0])
    assert len(truth) == 200
    weights = np.array([np.random.default_rng(i).uniform(-1, 1, 9) for i in range(200)])
    for _ in range(100):
        weights -= net.grad(weights)
    _, vec = lowest_two(net.hess(weights))
    rand = np.random.default_rng(1829).normal(size=weights.shape)
    rand /= np.linalg.norm(rand, axis=1, keepdims=True)
    grad = net.grad(weights)
    grad /= np.linalg.norm(grad, axis=1, keepdims=True)
    directions = [vec[:, :, 0], vec[:, :, 1], rand, grad]
    panels, methods = [weights], []
    for name, v in zip(DIRECTIONS, directions):
        for radius in (0.01, 0.1):
            plus, minus = weights + radius*v, weights - radius*v
            use_plus = net.loss(plus) <= net.loss(minus)
            panels.append(np.where(use_plus[:, None], plus, minus))
            methods.append((name, radius))
    states = np.vstack(panels)
    # Track time to target without conflating it with final loss.
    first = np.full(len(states), -1, dtype=int)
    for step in range(100, 20001):
        loss = net.loss(states)
        first[(first == -1) & (loss < .01)] = step
        if step < 20000:
            states -= net.grad(states)
    final = loss.reshape(len(panels), -1)
    hit = first.reshape(len(panels), -1)
    np.testing.assert_allclose(final[0], truth, atol=1e-9, rtol=1e-8)
    prior_miss = truth >= .01
    assert prior_miss.sum() == 33
    results, raw = [], []
    for j, (name, radius) in enumerate(methods, 1):
        miss = final[j] >= .01
        # Right-censored runs contribute the budget to capped time.
        new = np.where(hit[j] < 0, 20000, hit[j])
        ref = np.where(hit[0] < 0, 20000, hit[0])
        results.append(dict(direction=name, radius=radius, total=200, original_misses=33,
                            rescued=int((prior_miss & ~miss).sum()),
                            spoiled=int((~prior_miss & miss).sum()), misses=int(miss.sum()),
                            mean_capped_steps_saved=float(np.mean(ref-new)),
                            median_capped_steps_saved=float(np.median(ref-new)),
                            ref_mean_capped_steps=float(ref.mean()), ref_median_capped_steps=float(np.median(ref))))
        for i in range(200):
            raw.append(dict(seed=i, direction=name, radius=radius, reference=truth[i],
                            treated=final[j, i], baseline_hit=hit[0, i], treated_hit=hit[j, i]))
    save("endpoints.csv", results)
    save("endpoints_by_start.csv", raw)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, nargs="?", default=REPO)
    run(parser.parse_args().repo)
