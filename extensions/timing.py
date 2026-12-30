"""Paired Apple Metal deployments. Run only on the designated timing seeds."""
from collections import defaultdict
from math import fsum, isfinite
from statistics import median

import numpy as np

from decisions import METHODS


def _orders(n, seed, methods=METHODS):
    """Random Latin squares balance each policy's position within each full block."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1973]))
    k = len(methods)
    for start in range(0, n, k):
        labels = rng.permutation(k)
        columns = rng.permutation(k)
        for offset in rng.permutation(k)[:n-start]:
            yield tuple(methods[j] for j in labels[(columns + offset) % k])


def _deploy(backend, cell, seed, data, target, policy, method, control):
    # attempt synchronizes MPS around the entire timed region, including model
    # construction, monitoring, any diagnostic and the CPU predict_one call.
    r = backend.attempt(cell, seed, data, target=target, method=method,
                        policy=policy, control=control)
    if r["device"] != "mps" or not isfinite(r["seconds"]) or r["seconds"] <= 0:
        raise RuntimeError("Expected a positive, synchronized MPS duration")
    cutoff = policy.choices[method].cutoff
    stop, hit, warn = r["stop"], r["hit"], bool(r["warning"])
    if not 0 <= stop <= cutoff or stop % 5 or len(r["accuracy"]) != 1 + stop//5:
        raise ValueError("Unexpected monitoring schedule")
    first = next((5*j for j, acc in enumerate(r["accuracy"]) if acc >= target), None)
    if hit != first or stop != (hit if hit is not None else policy.t if warn else cutoff):
        raise ValueError("Inconsistent first hit or stopping time")
    if warn and (method == "Fixed" or hit is not None):
        raise ValueError("Unexpected warning")
    return r


def run_timing(cell, policy, target, n, root=None, wave=0, control_policy=None):
    """Yield one flat row per seed and method. Exclude loading and warm-up.

    Each warm attempt has a distinct seed and an unreachable accuracy target
    to exercise the checkpoint path. All timed methods share each timed seed.
    TimeControl deploys the auxiliary policy's TimeRich rule on gradients.
    """
    import training

    if not isinstance(n, (int, np.integer)) or not 1 <= n <= 10000:
        raise ValueError("Expected 1 to 10000 timing seeds")
    if not np.isfinite(target) or not 0 <= target <= 1:
        raise ValueError("Expected an accuracy target between 0 and 1")
    routes = {k: (policy, k, False) for k in METHODS}
    if control_policy is not None:
        routes["TimeControl"] = (control_policy, "TimeRich", True)
    for selected, name, _ in routes.values():
        cutoff = selected.choices[name].cutoff
        if (selected.t != training.T or selected.deadline != training.D or selected.t % 5
                or cutoff % 5 or not selected.t < cutoff <= selected.deadline):
            raise ValueError("Policy and training checkpoints must agree")
    data = training.tensors(cell.split("_")[0], "mps", root=root)
    for j, route in enumerate(routes.values()):
        seed = training.seed_of(cell, "warm", j, wave)
        _deploy(training, cell, seed, data, 2., *route)

    order_seed = training.seed_of(cell, "timing", 0, wave)
    for i, order in enumerate(_orders(n, order_seed, tuple(routes))):
        seed = training.seed_of(cell, "timing", i, wave)
        runs = [_deploy(training, cell, seed, data, target, *routes[k]) for k in order]
        longest = max((r["accuracy"] for r in runs), key=len)
        # Preserve all timings even if the backend diverges across paired starts.
        aligned = all(np.array_equal(r["accuracy"], longest[:len(r["accuracy"])]) for r in runs)
        for position, (method, r) in enumerate(zip(order, runs)):
            selected, name, _ = routes[method]
            solved = r["hit"] is not None
            early = solved and r["hit"] <= policy.t
            yield dict(cell=cell, wave=wave, index=i, seed=seed, method=method, position=position,
                       target=float(target), device=r["device"], parameters=r["parameters"],
                       cutoff=selected.choices[name].cutoff, hit=r["hit"], stop=r["stop"],
                       solved=int(solved), early=int(early), warning=int(r["warning"]),
                       accepted=int(not early and not r["warning"]),
                       measured=int(not early and name.endswith("Rich")),
                       prefix_match=int(aligned), seconds=float(r["seconds"]))


def summarize(rows):
    """Total seconds per solve includes every failed or abandoned attempt.

    Accepted counts continuations past the checkpoint, including Fixed.
    Hits through the checkpoint are counted separately. Ratios with no solves
    are undefined. Input may be direct records or CSV round-tripped records.
    """
    groups = defaultdict(list)
    for r in rows:
        groups[r["cell"], int(r["wave"]), float(r["target"]), r["method"]].append(r)
    summary = []
    for (cell, wave, target, method), group in sorted(groups.items()):
        n = len(group)
        if len({int(r["seed"]) for r in group}) != n:
            raise ValueError("Duplicate timed attempt")
        elapsed = [float(r["seconds"]) for r in group]
        total = fsum(elapsed)
        solved = sum(int(r["solved"]) for r in group)
        abandoned = fsum(float(r["seconds"]) for r in group if int(r["warning"]))
        summary.append(dict(cell=cell, wave=wave, target=target, method=method, n=n,
                            solves=solved, success_rate=solved/n,
                            early=sum(int(r["early"]) for r in group),
                            accepted=sum(int(r["accepted"]) for r in group),
                            warnings=sum(int(r["warning"]) for r in group),
                            measured=sum(int(r["measured"]) for r in group),
                            prefix_mismatches=sum(1-int(r["prefix_match"]) for r in group),
                            seconds=total, abandoned_seconds=abandoned,
                            mean_seconds=total/n, median_seconds=median(elapsed),
                            seconds_per_solve=total/solved if solved else None))
    return summary
