"""Retrospective second derivatives of future loss at archived checkpoints."""
import csv
from paths import RESULTS

import numpy as np

from directions import lowest_two

from independent import backward



def hv(w, v):
    return backward(w + 1e-20j*v)[1].imag/1e-20


def third(w, v):
    # h=(1+i)*a gives h²=2ia², h⁴ real. Summing opposite points removes odd terms.
    a = .0005/np.maximum(1, np.linalg.norm(v, axis=1, keepdims=True))
    z = (1+1j)*a*v
    return (backward(w+z)[1]+backward(w-z)[1]).imag/(2*a*a)


def inner(a, b):
    return np.einsum("ij,ij->i", a, b)


def main():
    with (RESULTS/"per_start.csv").open(newline="") as file:
        replay = {(int(r["step"]), r["direction"], int(r["horizon"]), int(r["seed"])):
                  float(r["mean_delta"]) for r in csv.DictReader(file) if r["radius"] == "0.001"}
    initial = np.stack([np.random.default_rng(i).uniform(-1, 1, 9) for i in range(200)])
    rows = []
    for step in (100, 300):
        w = initial.copy()
        for _ in range(step):
            w -= backward(w)[1]
        h = np.stack([hv(w, e) for e in np.eye(9)], axis=2)
        _, v = lowest_two(h)
        p = np.vstack((v[:, :, 0], v[:, :, 1]))
        q = np.zeros_like(p)
        w = np.vstack((w, w))
        for t in range(701):
            g = backward(w)[1]
            hp = hv(w, p)
            if t in (0, 100, 300, 700):
                linear = inner(p, hp)
                extra = inner(g, q)
                full = linear + extra
                for direction, a in [("lowest", 0), ("second", 200)]:
                    ix = slice(a, a+200)
                    finite = np.array([replay[step, direction, t, i] for i in range(200)])*2e6
                    rows.append(dict(step=step, direction=direction, horizon=t,
                        total=200, positive_curvature=int((full[ix] > 0).sum()),
                        tangent_only_wrong_sign=int((linear[ix] * full[ix] < 0).sum()),
                        full_vs_finite_wrong_sign=int((full[ix] * finite < 0).sum()),
                        median_abs_curvature=float(np.median(abs(full[ix]))),
                        median_abs_difference_vs_finite=float(np.median(abs(full[ix]-finite)))))
            if t < 700:
                q = q - hv(w, q) - third(w, p)
                p = p - hp
                w = w - g
    with (RESULTS/"response.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
