"""Independent 2-2-1 verification using an explicit sigmoid backward pass.

Build the Hessian only at step 100 with complex-step differentiation. Check both
oriented losses against check_pilot.py and the selected outcomes against endpoint.py.
"""
import csv
from paths import RESULTS
import numpy as np

from directions import lowest_two

X = np.array([[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=float)
TARGET = np.array([0, 1, 1, 0])


def backward(p):
    a = X @ p[:, :3].T
    b = X @ p[:, 3:6].T
    h1 = 1/(1+np.exp(-a))
    h2 = 1/(1+np.exp(-b))
    out = 1/(1+np.exp(-(h1*p[:, 6] + h2*p[:, 7] + p[:, 8])))
    residual = out - TARGET[:, None]
    delta = residual * out*(1-out)/2
    dw1 = ((delta*h1*(1-h1)*p[:, 6]).T @ X)
    dw2 = ((delta*h2*(1-h2)*p[:, 7]).T @ X)
    dv = np.stack([(delta*h1).sum(0), (delta*h2).sum(0), delta.sum(0)], axis=1)
    return (residual**2).mean(0), np.concatenate((dw1, dw2, dv), axis=1)


def verify():
    weights = np.stack([np.random.Generator(np.random.PCG64(i)).uniform(-1, 1, 9)
                        for i in range(200)])
    for _ in range(100):
        weights -= backward(weights)[1]
    h = np.stack([backward(weights+1e-20j*e)[1].imag/1e-20 for e in np.eye(9)], axis=2)
    np.testing.assert_allclose(h, h.transpose(0, 2, 1), atol=1e-14)
    _, v = lowest_two(h)
    r = np.random.default_rng(1829).normal(size=weights.shape)
    g = backward(weights)[1]
    vectors = {"lowest": v[:, :, 0], "second": v[:, :, 1], "random": r, "gradient": g}
    with (RESULTS/"endpoints_by_start.csv").open(newline="") as file:
        ref = {(r["direction"], float(r["radius"]), int(r["seed"])): r for r in csv.DictReader(file)}
    with (RESULTS/"per_start.csv").open(newline="") as file:
        immediate = {(r["direction"], float(r["radius"]), int(r["seed"])): r
                     for r in csv.DictReader(file)
                     if r["step"] == "100" and r["horizon"] == "0" and float(r["radius"]) in (.01, .1)}
    assert len(immediate) == len(ref) == 1600
    out = []
    for name, axis in vectors.items():
        direction = axis / np.linalg.norm(axis, axis=1, keepdims=True)
        panels = [weights] + [weights + a*direction for a in (.01, -.01, .1, -.1)]
        p = np.vstack(panels)
        initial = backward(p)[0].reshape(5, 200)
        for t in range(100, 20000):
            p -= backward(p)[1]
        ends = backward(p)[0].reshape(5, 200)
        for j, r in [(1, .01), (3, .1)]:
            for offset, side in enumerate(("plus", "minus")):
                expected = [float(immediate[name, r, i][side]) for i in range(200)]
                np.testing.assert_allclose(initial[j+offset], expected, atol=1e-12, rtol=0)
            sign = initial[j] <= initial[j+1]
            base = ends[0]
            chosen = np.where(sign, ends[j], ends[j+1])
            other = np.where(sign, ends[j+1], ends[j])
            old = [ref[name, r, i] for i in range(200)]
            np.testing.assert_allclose(base, [float(z["reference"]) for z in old], atol=1e-9, rtol=1e-8)
            np.testing.assert_allclose(chosen, [float(z["treated"]) for z in old], atol=1e-9, rtol=1e-8)
            miss = base >= .01
            row = dict(direction=name, radius=r, helped=int((miss & (chosen < .01)).sum()),
                       spoiled=int((~miss & (chosen >= .01)).sum()),
                       other_helped=int((miss & (other < .01)).sum()),
                       other_spoiled=int((~miss & (other >= .01)).sum()),
                       at_least_one_rescue=int((miss & (np.minimum(chosen, other) < .01)).sum()),
                       expected_misses_random_sign=float(((chosen >= .01).sum() + (other >= .01).sum())/2))
            out.append(row)
            print(row, flush=True)
    with (RESULTS/"both_signs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(out[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    verify()
