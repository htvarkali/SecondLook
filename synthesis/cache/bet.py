"""Residual betting on a uniformly shuffled panel. See BET.md."""
from itertools import combinations
from operator import index

import numpy as np


FRACTIONS = (.015, .03, .06, .12, .24, .48, .80)
THRESHOLD = 100.000001
N = 12288
STEP = 1024
REPS = 32


def _values(err, pred, allowed, total_pred, size, selection):
    """Return mixture values at the requested prefix endpoints."""
    r = err - pred
    m = np.arange(size, size-len(r), -1, dtype=np.float64)
    remaining = (allowed-total_pred) - (np.cumsum(r)-r)
    # Compute (r-mu)/(1+mu) without cancellation near mu=-1.
    inside = (remaining > -m) & (remaining < m)
    increment = np.divide(m*r-remaining, m+remaining,
                          out=np.zeros_like(m), where=inside)
    impossible = (remaining < -m) | ((remaining == -m) & (r > -1))
    answer = np.zeros_like(m[selection])
    for fraction in FRACTIONS:
        log_value = np.cumsum(np.log1p(fraction*increment))[selection]
        answer += np.exp(np.minimum(log_value, 500.0))
    answer /= len(FRACTIONS)
    answer[np.maximum.accumulate(impossible)[selection]] = np.exp(500.0)
    return answer


def wealth(err, pred, allowed, total_pred, size=N):
    """Mixture e-values for a prefix. pred is the cached error probability."""
    err = np.asarray(err, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    size, allowed = index(size), index(allowed)
    if (err.ndim != 1 or err.shape != pred.shape or not 0 <= len(err) <= size
            or not 0 <= allowed <= size or not 0 <= total_pred-pred.sum() <= size-len(err)
            or not np.isin(err, (0,1)).all() or not np.isin(pred, (0,.5,1)).all()):
        raise ValueError("Invalid prefix or panel totals")
    return _values(err, pred, allowed, float(total_pred), size, slice(None))


def fit(bits, pred, target, prices, seed):
    """Select 1-3 scheduled looks using development paths only."""
    bits = np.asarray(bits)
    pred = np.asarray(pred,dtype=np.float64)
    target = index(target)
    if (bits.ndim != 2 or bits.shape[1] != N or not len(bits)
            or not np.isin(bits, (0,1)).all() or not 0 <= target <= N
            or pred.shape != (N,) or not np.isin(pred, (0,.5,1)).all()):
        raise ValueError("Expected binary panels and one or two cached error vectors averaged")
    grid = list(range(STEP,N,STEP))
    if any(not np.isfinite(prices[n]) or prices[n] <= 0 for n in grid+[N]):
        raise ValueError("Missing or invalid price")
    allowed = N-target
    total = float(pred.sum())
    passing = bits.sum(axis=1) <= allowed
    rng = np.random.default_rng(seed)
    triggers = np.empty((REPS,len(bits),len(grid)),dtype=bool)
    for rep in range(REPS):
        ids = rng.permutation(N)[:grid[-1]]
        q = pred[ids]
        for i,row in enumerate(bits):
            triggers[rep,i] = _values(row[ids],q,allowed,total,N,
                                     slice(STEP-1,None,STEP)) >= THRESHOLD
    best = None
    for count in (1,2,3):
        for lengths in combinations(grid,count):
            active = np.ones((REPS,len(bits)),dtype=bool)
            cost, images, prev = 0., REPS*len(bits)*N, 0
            for n in lengths:
                cost += int(active.sum())*float(prices[n-prev])
                stop = active & triggers[:,:,n//STEP-1]
                images -= int((stop & ~passing).sum())*(N-n)
                cost += int((stop & passing).sum())*float(prices[N-n])
                active &= ~stop
                prev = n
            cost += int(active.sum())*float(prices[N-prev])
            key = (cost,count,lengths,images)
            if best is None or key < best:
                best = key
    cost,_,lengths,images = best
    scenarios = REPS*len(bits)
    return dict(lengths=list(lengths), predicted_ns=cost/scenarios,
                predicted_images=images/scenarios, census=0, kind="bet")
