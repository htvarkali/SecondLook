"""Exact empirical restart mixture and an independent per-attempt Monte Carlo check."""
import numpy as np

EPSILON = 0.25
MC_ATTEMPTS = 100_000


def _vector(values, name, *, indicator=False):
    arr = np.asarray(values)
    if arr.ndim != 1 or not arr.size or arr.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a nonempty numeric vector")
    if not np.isfinite(arr).all() or (arr < 0).any():
        raise ValueError(f"{name} must be finite and nonnegative")
    if indicator:
        if not ((arr == 0) | (arr == 1)).all():
            raise ValueError(f"{name} must contain per-attempt success flags (0 or 1)")
        return arr.astype(bool)
    return arr.astype(float)


def _check_pairs(a, sa, b, sb, t, ca, cb, h):
    """Check consistency with a single first-hit time per row, even under censoring."""
    if not a.shape == sa.shape == b.shape == sb.shape:
        raise ValueError("All four vectors must have the same length")
    if (a != np.rint(a)).any() or (a > ca).any() or ((~sa) & (a != ca)).any():
        raise ValueError("Timeout must hit by its cutoff or spend the full cutoff")
    early = a <= t
    if (early & ((~sb) | (a != b))).any():
        raise ValueError("Both rules must take all hits through the checkpoint without fees")

    # Subtract the possibly fractional charge only on survivors. All update counts
    # must then be integers. A continued miss cannot hide an earlier Timeout hit.
    u = np.rint(b - h)
    paid = np.isclose(u + h, b, rtol=1e-13, atol=1e-10)
    warn = (~sb) & (u == t)
    miss = (~sb) & (u == cb) & ((~sa) | (a > cb))
    hit = sb & (u > t) & (u <= cb) & np.where(sa, u == a, u > ca)
    if ((~early) & ~(paid & (warn | miss | hit))).any():
        raise ValueError("Inconsistent diagnostic outcome, first-hit time or measurement fee")


def _divide(num, den):
    return float(num / den) if den > 0 else float("nan")


def summarize_fallback(timeout_cost, timeout_hit, diagnostic_cost, diagnostic_hit,
                       t, cutoff_a, cutoff_b, h, seed):
    """Summarize fixed policies on paired attempts, with one fee included in B's cost.

    The exact result is for the empirical law. The Monte Carlo sample uses replacement
    and one new policy choice per attempt. No-solve or zero-reference ratios are NaN.
    """
    if any(not isinstance(x, (int, float, np.integer, np.floating)) or isinstance(x, bool)
           or not np.isfinite(x) or x != int(x) for x in (t, cutoff_a, cutoff_b)):
        raise ValueError("Checkpoint and cutoffs must be integer update counts")
    if t < 1 or min(cutoff_a, cutoff_b) <= t:
        raise ValueError("Cutoffs must both exceed the positive checkpoint")
    if (not isinstance(h, (int, float, np.integer, np.floating)) or isinstance(h, bool)
            or not np.isfinite(h) or h < 1):
        raise ValueError("Expected a finite diagnostic price of at least one update")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Expected a nonnegative integer seed")
    t, ca, cb, h = int(t), int(cutoff_a), int(cutoff_b), float(h)
    a = _vector(timeout_cost, "timeout_cost")
    b = _vector(diagnostic_cost, "diagnostic_cost")
    sa = _vector(timeout_hit, "timeout_hit", indicator=True)
    sb = _vector(diagnostic_hit, "diagnostic_hit", indicator=True)
    _check_pairs(a, sa, b, sb, t, ca, cb, h)

    gamma = max((t + h) / (t + 1), (cb + h) / ca)
    w = EPSILON / gamma
    p = w / (1 + w)
    cap = 1 + w * gamma
    # The additive term is essential on a hit immediately after the checkpoint.
    envelope = gamma * a + (sb & (a > 0))
    if np.any((b > envelope) & ~np.isclose(b, envelope, rtol=1e-13, atol=1e-10)):
        raise ArithmeticError("Per-attempt inequality failed")
    rate = (sa.mean() + w * sb.mean()) / (1 + w)
    work = (a.mean() + w * b.mean()) / (1 + w)
    ref = _divide(a.sum(), sa.sum())
    exact = _divide(work, rate)
    ratio = _divide(exact, ref)
    applicable = bool(sa.any() and (a > 0).any())
    if applicable and (not np.isfinite(ratio) or ratio > cap + 1e-12):
        raise ArithmeticError("Exact empirical mixture exceeded the expected cost bound")

    rng = np.random.default_rng(seed)
    idx = rng.integers(len(a), size=MC_ATTEMPTS)
    choose_b = rng.random(MC_ATTEMPTS) < p
    mc_cost = np.where(choose_b, b[idx], a[idx])
    mc_hit = np.where(choose_b, sb[idx], sa[idx])
    estimate = _divide(mc_cost.sum(), mc_hit.sum())

    # Delta-method standard error under the known empirical mixture distribution.
    # The timeout reference is exact here. This measures only simulation noise.
    se = float("nan")
    if rate > 0:
        second = (np.mean((a - exact * sa)**2) + w * np.mean((b - exact * sb)**2)) / (1 + w)
        se = float(np.sqrt(second / MC_ATTEMPTS) / rate)
    return dict(
        n=len(a), timeout_hits=int(sa.sum()), diagnostic_hits=int(sb.sum()),
        gamma=gamma, epsilon=EPSILON, w=w, p_diagnostic=p,
        timeout_cost_per_solve=ref, diagnostic_cost_per_solve=_divide(b.sum(), sb.sum()),
        mix_hit_rate=float(rate), mix_work_per_attempt=float(work), mix_cost_per_solve=exact,
        mix_vs_timeout_ratio=ratio, bound_applicable=int(applicable),
        bound_ratio=cap if applicable else float("nan"),
        mc_seed=int(seed), mc_attempts=MC_ATTEMPTS, mc_diagnostic_attempts=int(choose_b.sum()),
        mc_hits=int(mc_hit.sum()), mc_cost_per_solve=estimate, mc_ratio=_divide(estimate, ref),
        mc_se=se, mc_ratio_se=_divide(se, ref),
    )
