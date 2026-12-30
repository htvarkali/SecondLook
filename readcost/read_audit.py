"""Replay the live read-policy trial without loading images or training code."""

import numpy as np
from check_sync import (
    CHECK_KEYS,
    ROW_KEYS,
    RULES,
    TASKS,
    N,
    _integers,
    _packed,
    _require,
    _unpack,
)

MODELS = ("plain", "residual")
ARMS = ("full", "fixed", "adaptive", "joint")
SIZES = (0, *range(512, N, 512))
TICKS = 2**32
FIELDS = ROW_KEYS | {"model"}


def _roster():
    """Reconstruct the blocked order independently of the training harness."""
    for m, model in enumerate(MODELS):
        for i in range((24, 8)[m]):
            for d in (i % 2, 1 - i % 2):
                seed = 481000 + 10000 * m + 1000 * d + i
                rng = np.random.Generator(np.random.PCG64(46001 + 1000 * m + 100 * d + i // 4))
                names = rng.permutation(4)
                shift = rng.permutation(4)[i % 4]
                arms = [ARMS[names[(v + shift) % 4]] for v in (0, 1, 3, 2)]
                yield model, TASKS[d], seed, arms


def _validate(policies):
    """Check both components including actions off the measured path."""
    _require(isinstance(policies, dict), "Expected policy mapping")
    for task in TASKS:
        group = policies.get(task)
        _require(isinstance(group, dict), "Missing task policies")
        target = RULES[task][1]
        for arm in ARMS[1:]:
            rule = group.get(arm)
            _require(isinstance(rule, dict), "Missing arm policies")
            ticks = rule.get("other_ticks")
            _require(type(ticks) is int and 0 <= ticks <= TICKS, "Invalid mixing probability")
            _require(rule.get("ticks", TICKS) == TICKS, "Wrong randomization scale")
            for key in ("safe", "other"):
                table = rule.get(key)
                _require(isinstance(table, list) and len(table) == len(SIZES), "Wrong table size")
                for i, row in enumerate(table):
                    width = min(target, SIZES[i] + 1)
                    _require(isinstance(row, list) and len(row) == width, "Wrong state count")
                    _require(
                        all(
                            type(a) is int and (a == 0 or (a == -1 and i > 0) or i < a < len(SIZES))
                            for a in row
                        ),
                        "Invalid read action",
                    )


def _stages(table, target, bits):
    """Resolve destinations from observed counts alone. Ignore recorded stage counts."""
    i = x = 0
    totals = []
    while True:
        action = table[i][x] if table is not None and x < target else 0
        if action == -1:
            _require(len(bits) == SIZES[i], "Read beyond a rejection")
            return totals
        if action == 0:
            _require(len(bits) == N, "Missing full verification")
            return [*totals, int(bits.sum())]
        i = action
        _require(len(bits) >= SIZES[i], "Missing requested prefix")
        x = int(bits[: SIZES[i]].sum())
        totals.append(x)


def _receipt(row, model, task, seed, arm, table, order):
    _require(isinstance(row, dict) and row.keys() == FIELDS, "Invalid receipt fields")
    _integers(row, ("wall_ns", "audit_ns", "seed", "stop", "images", "secondary", "final_correct"))
    actual = row["model"], row["task"], row["seed"], row["arm"]
    _require(actual == (model, task, seed, arm), "Wrong roster")
    _require(row["wall_ns"] > 0 and row["audit_ns"] > 0, "Invalid clock")
    _require(type(row["solved"]) is bool and 0 <= row["secondary"] <= 2000, "Invalid outcome")
    weights = _packed(row["weights"], 256)
    final = _unpack(row["final_bits"], N)
    _require(row["final_correct"] == int(final.sum()), "Invalid terminal count")
    start, target = RULES[task][:2]
    steps = range(start, 241, 10)
    checks = row["checks"]
    _require(isinstance(checks, list) and 0 < len(checks) <= len(steps), "Invalid check list")
    _require(
        row["stop"] == steps[len(checks) - 1] and (row["solved"] or row["stop"] == 240),
        "Wrong stop",
    )
    records = {}
    for i, check in enumerate(checks):
        _require(isinstance(check, dict) and check.keys() == CHECK_KEYS, "Invalid check fields")
        _integers(check, ("step", "images", "count"))
        n = check["images"]
        _require(
            check["step"] == steps[i] and (n == N or n in SIZES[1:]), "Invalid schedule or size"
        )
        bits = _unpack(check["bits"], n)
        stages = _stages(table, target, bits)
        _require(
            isinstance(check["stages"], list)
            and all(type(x) is int for x in check["stages"])
            and check["stages"] == stages
            and check["count"] == stages[-1],
            "Invalid cumulative counts",
        )
        hit = n == N and stages[-1] >= target
        _require(hit == (i + 1 == len(checks) and row["solved"]), "Incorrect hit or stop")
        records[steps[i]] = (order[:n], bits)
    _require(sum(check["images"] for check in checks) == row["images"], "Image count mismatch")
    return (weights, row["secondary"], final.tobytes()), final, records


def audit(rows, policies):
    """Reject malformed receipts. Separate policy misses from prediction conflicts."""
    _require(isinstance(rows, list) and len(rows) == 256, "Incomplete roster")
    _validate(policies)
    conflicts, first_misses, terminal_misses = [], [], []
    compared = 0
    canonical = np.arange(N)
    for block, (model, task, seed, arms) in enumerate(_roster()):
        target = RULES[task][1]
        order = np.random.Generator(np.random.PCG64(seed + 600000)).permutation(N)
        tick = int(np.random.Generator(np.random.PCG64(seed + 700000)).integers(TICKS))
        seen, endpoints, checks, outcomes = {}, {}, {}, {}
        for j, arm in enumerate(arms):
            row = rows[4 * block + j]
            table = None
            if arm != "full":
                rule = policies[task][arm]
                table = rule["other" if tick < rule["other_ticks"] else "safe"]
            endpoint, final, records = _receipt(
                row, model, task, seed, arm, table, canonical if arm == "full" else order
            )
            stop = row["stop"]
            checks[arm] = records
            outcomes[arm] = stop, row["solved"]
            if endpoint != endpoints.setdefault(stop, endpoint):
                conflicts.append([task, seed, arm, stop, "terminal state mismatch"])
            ids, bits = records[stop]
            if len(ids) < N and row["final_correct"] >= target and np.array_equal(bits, final[ids]):
                terminal_misses.append([task, seed, arm, stop])
            for step, (ids, bits) in [*records.items(), (stop, (canonical, final))]:
                if step not in seen:
                    seen[step] = np.full(N, -1, dtype=np.int8)
                ref = seen[step]
                known = ref[ids] != -1
                compared += int(known.sum())
                if np.any(known & (ref[ids] != bits)):
                    conflicts.append([task, seed, arm, step, "prediction mismatch"])
                ref[ids[~known]] = bits[~known]
        first, solved = outcomes["full"]
        if solved:
            full = checks["full"][first][1]
            for arm in ARMS[1:]:
                if first in checks[arm]:
                    ids, bits = checks[arm][first]
                    if len(ids) < N and np.array_equal(bits, full[ids]):
                        first_misses.append([task, seed, arm, first])
    return {
        "passed": not conflicts,
        "conflicts": conflicts,
        "matched_positions_checked": compared,
        "first_hit_misses": first_misses,
        "terminal_misses": terminal_misses,
    }
