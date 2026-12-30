"""Development-only cross-check of full-budget first hits and diagnostics.

Run from the repository root with python3 -B src/check_paths.py. This script
does not fit or select policies, read evaluation files, or generate a split.
"""
from unittest.mock import patch

import numpy as np
from trajectories import diagnostics, initial, train


# Specification from notes/experiment-plan.md, independent of the generator.
SETTINGS = ((2, 2, 1, 20000), (2, 3, 4, 20000), (2, 4, 8, 20000),
            (3, 3, 4, 40000), (3, 4, 4, 40000))
N = 64
STEP = 1e-20
MISS = 10**9


def truth_table(d):
    """Parity by a product of signs. Sum examples in reverse binary order."""
    x = np.indices((2,) * d).reshape(d, -1).T[::-1].astype(float)
    y = (1 - np.prod(1 - 2*x, axis=1)) / 2
    return np.column_stack((x, np.ones(len(x)))), y


def evaluate(w, x, y, m):
    """Independent full-MSE gradient, analytic also for complex perturbations."""
    hidden_w = w[:, :-m-1].reshape(len(w), m, x.shape[1])
    readout = w[:, -m-1:-1]
    hidden = 1 / (1 + np.exp(-(x @ hidden_w.swapaxes(1, 2))))
    logits = (hidden * readout[:, None]).sum(axis=2) + w[:, -1:]
    predicted = 1 / (1 + np.exp(-logits))
    residual = predicted - y
    delta = 2 * residual * predicted * (1-predicted) / len(x)
    grad = np.empty_like(w)
    local = delta[:, :, None] * hidden * (1-hidden)
    grad[:, :-m-1] = ((local.swapaxes(1, 2) @ x) * readout[:, :, None]).reshape(len(w), -1)
    grad[:, -m-1:-1] = (hidden * delta[:, :, None]).sum(axis=1)
    grad[:, -1] = delta.sum(axis=1)
    return np.mean(residual**2, axis=1), grad


def perturb(w):
    """One imaginary perturbation per coordinate and per start."""
    eye = np.eye(w.shape[1])
    return (w[:, None, :] + STEP * 1j * eye).reshape(-1, w.shape[1])


def error(a, b):
    return float(np.max(np.abs(a - b)))


def verify(i):
    d, m, radius, deadline = SETTINGS[i]
    net, budget, generated = initial(i, 0)
    assert (net.d, net.m, budget) == (d, m, deadline)
    rng = np.random.default_rng(np.random.SeedSequence([20261229, 0, i]))
    start = rng.uniform(-radius, radius, size=(N, m*(d+2)+1))
    np.testing.assert_array_equal(start, generated[:N])
    x, y = truth_table(d)
    actual, terminal = train(net, start, deadline)
    single, single_end = train(net, start, deadline, workers=1)
    np.testing.assert_array_equal(actual, single)
    np.testing.assert_array_equal(terminal, single_end)
    # Singular values alone cannot distinguish a product from its transpose.
    # Inspect the actual matrix passed to the SVD in the diagnostic routine.
    with patch.object(np.linalg, "svd", wraps=np.linalg.svd) as svd:
        fields = diagnostics(net, start)
        svd.assert_called_once()
        tangent = svd.call_args.args[0]
    w = start.copy()
    z = perturb(start)
    margin = np.inf
    hit = np.full(N, MISS)
    end = np.empty_like(start)
    errors = dict(gradient=0., hessian=0., features=0.)
    early, late = [], []
    for t in range(deadline + 1):
        loss, grad = evaluate(w, x, y, m)
        active = hit == MISS
        margin = min(margin, np.min(np.abs(loss[active] - .01), initial=np.inf))
        new = (loss < .01) & active
        hit[new], end[new] = t, w[new]
        if t == deadline:
            end[hit == MISS] = w[hit == MISS]
            break
        if t < 100:
            # Differentiate the entire 100-update map directly, without Hessians.
            z -= evaluate(z, x, y, m)[1]
        if (t <= 100 and t % 10 == 0) or (t <= 1000 and t % 100 == 0):
            pair = np.column_stack((np.log(loss), np.log(np.sqrt((grad**2).sum(1)) + 1e-12)))
            if t <= 100:
                early.append(pair)
            if t % 100 == 0:
                late.append(pair)
        if t in (0, 100, 1000):
            l_complex, g_complex = evaluate(perturb(w), x, y, m)
            g = l_complex.imag.reshape(w.shape) / STEP
            h = g_complex.imag.reshape(N, net.p, net.p).swapaxes(1, 2) / STEP
            errors["gradient"] = max(errors["gradient"], error(g, grad), error(g, net.grad(w)))
            errors["hessian"] = max(errors["hessian"], error(h, net.hess(w)), error(h, h.swapaxes(1, 2)))
        if t == 100:
            ev = np.linalg.eigvalsh(h)
            sp = np.column_stack((ev[:, :2], ev[:, -1], np.trace(h, axis1=1, axis2=2)))
            scale = np.maximum(1e-12, np.abs(ev).max(axis=1, keepdims=True))
            expected = dict(Matched=pair, Weights=w.copy(), Curvature=np.column_stack((pair, sp)),
                            TransferCurvature=np.column_stack((pair, sp/scale)),
                            Width=np.column_stack((pair, sp, ev[:, m-1])))
            jac = z.imag.reshape(N, net.p, net.p).swapaxes(1, 2) / STEP
            errors["jacobian"] = error(tangent, jac)
        w -= grad
    np.testing.assert_array_equal(hit, actual)
    errors["parameters"] = error(terminal, end)
    errors["loss"] = error(net.loss(terminal), evaluate(end, x, y, m)[0])
    expected.update(History=np.column_stack(early), Late=np.column_stack(late))
    errors["features"] = max(error(fields[k], v) for k, v in expected.items())

    # An exact inclusive-boundary check at the latest hit of the sample.
    solved = hit < MISS
    row = np.argmax(np.where(solved, hit, -1))
    last = int(hit[row])
    assert 0 < last <= deadline
    for cutoff, want in ((last-1, MISS), (last, last)):
        found, _ = train(net, start[row:row+1], cutoff)
        assert found.item() == want
    assert train(net, terminal[row:row+1], 0)[0].item() == 0

    # A small matrix error need not imply a small log error near singularity.
    sv = np.linalg.svd(jac, compute_uv=False)
    exponents = np.log(np.maximum(1e-15, sv)) / 100
    ill = fields["ill"] | (sv[:, -1] < 1e-12 * sv[:, 0])
    floor_changed = (fields["floor"] != (sv <= 1e-15).sum(axis=1)).sum()
    errors["log_all"] = error(fields["Tangent"], exponents)
    errors["log_regular"] = error(fields["Tangent"][~ill], exponents[~ill])
    observations = int(np.minimum(hit, deadline).sum()) + N
    print(f"{d}-{m}-1 solved={solved.sum()}/{N} last={last} ill={ill.sum()} "
          f"floor_changed={floor_changed} observations={observations} margin={margin:.6g}",
          " ".join(f"{k}={v:.6g}" for k, v in errors.items()),
          flush=True)
    assert max(errors["gradient"], errors["hessian"]) < 1e-12
    assert max(errors["features"], errors["jacobian"]) < 1e-8
    assert max(errors["loss"], errors["parameters"]) < 1e-7
    assert errors["log_regular"] < 1e-4 and errors["log_all"] < 1e-2


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    for index in range(len(SETTINGS)):
        verify(index)
