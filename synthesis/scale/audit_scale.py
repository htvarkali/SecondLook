"""Reconstruct training receipts without loading models, datasets, or the collector."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

from stats_scale import ARMS, STARTS


def _reference():
    # Avoid resolving a same-named analyzer from another experiment.
    path = Path(__file__).resolve().parents[1] / "priority" / "analyze.py"
    spec = spec_from_file_location("_scale_reference", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ref = _reference()
N = ref.N
GRID = list(range(64, 185, 8))
TASKS = ("average", "segments")
TESTS = ("uniform", "single", "margin")
RANKED = ("single", "margin", "fixed", "move", "late_move")
MOVING = ("move", "late_move")
require = ref.require


def _clock(value, positive=False):
    require(type(value) is int and value >= int(positive), "Invalid clock")
    return value


def _steps(arm, plan):
    if arm == "schedule":
        steps = plan["schedule"]
        require(steps and sorted(set(steps)) == list(steps)
                and all(step in GRID for step in steps), "Invalid schedule")
        return steps
    if arm in ("late", "late_move"):
        require(plan["late"] in GRID, "Invalid late start")
        return GRID[GRID.index(plan["late"]):]
    return GRID


def _observation(q, errors, ids, full):
    lengths = q["chunks"]
    require(len(lengths) and all(type(v) is int and v > 0 for v in lengths)
            and sum(lengths) <= N, "Invalid chunk lengths")
    n = sum(lengths)
    bits = errors[ids[:n]] if ids is not None else errors[:n].copy()
    flips = q["flips"]
    require(all(type(j) is int and 0 <= j < n for j in flips)
            and sorted(set(flips)) == flips and not (full and flips), "Invalid deltas")
    if flips:
        bits[flips] ^= 1
    require(sha256(np.packbits(bits).tobytes()).hexdigest() == q["digest"],
            "Prediction digest mismatch")
    return bits


def _decision(bits, ids, arm, rule, budget):
    if ids is None:
        return [N], False
    if arm in TESTS:
        # Independent exact integer hypergeometric tail sums.
        return ref.replay(bits, rule, budget)
    lengths = rule["lengths"]
    require(list(lengths) == sorted(set(lengths)) and
            all(type(v) is int and 0 < v < N for v in lengths), "Invalid exact policy")
    boundaries = [0, *lengths, N]
    chunks = []
    for l, r in zip(boundaries, boundaries[1:]):
        require(r <= len(bits), "Truncated exact observation")
        chunks.append(r-l)
        if r < N and int(bits[:r].sum()) > budget:
            return chunks, True
    return chunks, False


def _initial(values, bits, arm, rule, seed):
    require(np.isfinite(values).all() and not np.any((values < 0) & (bits == 0))
            and not np.any((values > 0) & (bits == 1)), "Margin sign mismatch")
    # Ties are resolved by original position. An exact zero need not be correct.
    order = np.lexsort((np.arange(N), values))
    if arm not in TESTS:
        return order
    count = rule["census"]
    random = np.random.default_rng(616000+seed).permutation(N)
    return np.r_[order[:count], random[np.argsort(order)[random] >= count]]


def _next(ids, bits, budget):
    # A stable partition by the observed witness flag retains all unseen IDs.
    witness = np.zeros(N, dtype=bool)
    witness[:len(bits)] = (bits == 1) & (bits.cumsum() <= budget + 1)
    require(int(witness.sum()) == budget + 1, "Not enough observed errors")
    return np.r_[ids[witness], ids[~witness]]


def _row(arm, row, seed, plan, budget, ref_bits, first, share, margins):
    require(row["seed"] == seed and row["share"] == share, "Wrong seed or table share")
    setup = _clock(row["setup"], True) + _clock(row["share"])
    order = _clock(row["sort"])
    require((order > 0) == (arm == "uniform"), "Initial shuffle clock mismatch")
    ids = np.random.default_rng(616000+seed).permutation(N) if arm == "uniform" else None
    rule = plan["rules"].get(arm)
    steps = _steps(arm, plan)
    checks = row["checks"]
    require(0 < len(checks) <= len(steps), "Invalid check count")
    used_rank = False
    stop = None
    train = check = items = mismatch = invalid = wrong = 0
    for j, q in enumerate(checks):
        step = steps[j]
        require(step == q["step"], "Unexpected step or schedule")
        require(stop is None or arm == "full", "Check after a reported hit")
        bits = _observation(q, ref_bits[step], ids, arm == "full")
        chunks, reject = _decision(bits, ids, arm, rule, budget)
        require(chunks == q["chunks"] and reject == q["reject"], "Decision mismatch")
        passed = not reject and int(bits.sum()) <= budget
        actual_pass = int(ref_bits[step].sum()) <= budget
        mismatch += len(q["flips"])
        wrong += int(reject and actual_pass)
        invalid += int(passed and not actual_pass)
        # Full records its whole trajectory to audit the other arms, but the
        # priced loop stops at its first hit. Validate even the uncharged tail.
        work = _clock(q["train"], True)
        scoring = _clock(q["read"], True)
        rearrange = _clock(q["reorder"])
        if stop is None:
            train += work
            check += scoring
            order += rearrange
            items += len(bits)
            if passed:
                stop = step
        if not passed and step != GRID[-1] and arm in RANKED:
            if ids is None:
                require(rearrange > 0 and row["priority"] in margins,
                        "Missing margin vector or ranking charge")
                ids = _initial(margins[row["priority"]], bits, arm, rule, seed)
                used_rank = True
            elif arm in MOVING:
                require(rearrange > 0, "Unpaid witness promotion")
                ids = _next(ids, bits, budget)
    require(used_rank == (row["priority"] is not None), "Unexpected margin vector")
    require(row["hit"] == stop and
            (len(checks) == len(steps) or (stop is not None and arm != "full")),
            "Unreproducible stop")
    tail = _clock(row["tail"])
    require((tail > 0) == (stop is None and steps[-1] != GRID[-1]),
            "Incorrect post-schedule training charge")
    train += tail
    return dict(seed=seed, first=first, hit=None if invalid else stop,
                ns=setup+order+train+check, setup_ns=setup, order_ns=order, train_ns=train,
                check_ns=check, items=items, mismatch=mismatch, invalid=invalid, wrong=wrong)


def audit_group(record, task, i, plan, prices):
    """Audit one matched group. Prices are full integer costs of three table builds."""
    require(task in TASKS and type(i) is int and 0 <= i < STARTS, "Invalid group")
    require(set(record["rows"]) == set(ARMS) and set(prices) == set(TESTS), "Missing arm or price")
    require(set(record["full"]) == {str(t) for t in GRID}, "Incomplete full trajectory")
    seed = 520000 + 100*TASKS.index(task) + i
    budget = N - plan["target"]
    require(0 <= budget < N, "Invalid target")
    ref_bits = {step: ref.bits(record["full"][str(step)]) for step in GRID}
    require(all(len(bits) == N for bits in ref_bits.values()), "Incorrect panel length")
    first = next((step for step in GRID if int(ref_bits[step].sum()) <= budget), None)

    keys = {r["priority"] for r in record["rows"].values() if r["priority"] is not None}
    require(set(record["margins"]) == keys, "Incomplete or surplus margin data")
    margins = {}
    for key in keys:
        raw = bytes.fromhex(record["margins"][key])
        require(len(raw) == 4*N and sha256(raw).hexdigest() == key, "Incorrect margin digest")
        margins[key] = np.frombuffer(raw, dtype="<f4")
    answer = {}
    for arm in ARMS:
        base, extra = divmod(_clock(prices.get(arm, 0), arm in TESTS), STARTS)
        answer[arm] = _row(arm, record["rows"][arm], seed, plan, budget, ref_bits,
                           first, base+int(i < extra), margins)
    return answer
