"""Exact one-sided, without-replacement rejection thresholds for one checkpoint.

Use one uniform random permutation of the n validation positions. At cumulative
look t reject a proposed checkpoint if its first t predictions have at most
the corresponding cutoff correct. All survivors proceed to another look or
full evaluation. The rule never declares success on a prefix.

The reported rejection probability is exact at k correct. For a fixed set of
positions, turning errors into correct answers cannot trigger a new rejection.
Coupling all hit counts using this same permutation proves that k is the
worst case among checkpoints reaching the target. The guarantee requires
predictions independent of the random ordering, including batch composition.
"""

from math import comb


def _decimal(value):
    """Return exact decimal counts even under Python's int-to-string limit."""
    parts = []
    while value >= 10**500:
        value, last = divmod(value, 10**500)
        parts.append(f"{last:0500d}")
    return str(value) + "".join(reversed(parts))


def _look(n, k, t, budget, times, cuts, weights):
    """Spend up to budget additional complete strings at cumulative position t.

    Record only previous effective cuts. Entry i of paths at absolute count h
    counts extensions from (times[i], cuts[i]) to (t, h) that survive every
    intermediate cut. Index zero stands for the empty prefix. Cuts are
    nondecreasing, so at the last cut's height only its own suffix of zeros
    survives. The recurrence counts marked successes by last violated cut.
    """
    start = cuts[-1]
    paths = [0] * len(times)
    paths[-1] = 1
    spent = 0
    suffix = n - t
    # C(suffix, k-h) is zero until the remaining hits fit in the suffix.
    completions = comb(suffix, k - start)
    for h in range(start, min(k, t) + 1):
        extra = paths[0] * completions
        if spent + extra > budget:
            return h - 1, spent, paths
        spent += extra
        # Flip a marked success to failure. Either the resulting string
        # survives, or its last violated cut j determines a prefix and suffix.
        # Iterate i upwards so paths[j] still corresponds to h for all j > i.
        for i, (s, c) in enumerate(zip(times, cuts)):
            marked = (t - s - h + c) * paths[i]
            for j in range(i + 1, len(times)):
                marked += weights[j][i] * paths[j]
            paths[i] = marked // (h + 1 - c)
        left = k - h
        if left <= suffix:
            completions = completions * left // (suffix - left + 1)
        elif left == suffix + 1:
            completions = 1
    raise ArithmeticError("A risk budget below one cannot reject all strings")


def boundaries(n, k, looks, alpha_num=1, alpha_den=100):
    """Greedy equal cumulative risk spending, with unused mass carried forward.

    Input looks are strictly increasing cumulative sizes in 1..n-1. The full
    check is implicit. Look j admits at most j/m of the requested total risk
    across the first j looks. A cutoff of -1 means rejection is impossible.
    All decision arithmetic is integer. The final float is for display only.
    """
    looks = list(looks)
    if any(type(x) is not int for x in [n, k, alpha_num, alpha_den, *looks]):
        raise TypeError("Expected Python integers")
    if not 1 <= k <= n or not 0 <= alpha_num < alpha_den:
        raise ValueError("Expected 1 <= k <= n and risk in [0,1)")
    if not looks or any(s >= t for s, t in zip([0] + looks, looks + [n])):
        raise ValueError("Expected increasing cumulative look sizes in 1..n-1")
    total = comb(n, k)
    times, cuts, weights = [0], [0], [[]]
    cutoffs, cumulative = [], []
    rejected = 0
    for j, t in enumerate(looks, 1):
        cap = total * alpha_num * j // (alpha_den * len(looks))
        cutoff, extra, counts = _look(n, k, t, cap - rejected, times, cuts, weights)
        rejected += extra
        cutoffs.append(cutoff)
        cumulative.append(_decimal(rejected))
        if cutoff >= 0:
            weights.append([(cutoff + 1 - c) * count for c, count in zip(cuts, counts)])
            times.append(t)
            cuts.append(cutoff)
    return {
        "n": n,
        "k": k,
        "looks": looks,
        "alpha_num": alpha_num,
        "alpha_den": alpha_den,
        "cutoffs": cutoffs,
        "cumulative_reject": cumulative,
        "reject": cumulative[-1],
        "total": _decimal(total),
        "probability": rejected / total,
    }
