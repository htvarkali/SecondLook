"""Offline receipt validation independent of the training code and device."""

import re

import numpy as np

TASKS = ("noisy100", "tiny200")
ARMS = ("legacy", "fast", "twin", "one", "pair", "stride")
# First step, target, single cutoff, first cutoff, bypass above, second cutoff.
RULES = {
    "noisy100": (140, 486, 265, 181, 201, 305),
    "tiny200": (100, 117, 57, 37, 44, 64),
}
N = 6000
ROW_KEYS = {
    "task",
    "seed",
    "arm",
    "stop",
    "solved",
    "wall_ns",
    "audit_ns",
    "images",
    "secondary",
    "final_correct",
    "final_bits",
    "weights",
    "checks",
}
CHECK_KEYS = {"step", "images", "count", "stages", "bits"}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _integers(row, fields):
    _require(all(type(row[k]) is int for k in fields), "Invalid integer")


def _packed(word, bits):
    _require(
        isinstance(word, str) and len(word) == bits // 4 and re.fullmatch("[0-9a-fA-F]+", word),
        "Invalid packed bits or weight digest",
    )
    return bytes.fromhex(word)


def _unpack(word, length):
    return np.unpackbits(np.frombuffer(_packed(word, length), dtype=np.uint8), bitorder="big")


def _roster():
    for i in range(36):
        for d in (i % 2, 1 - i % 2):
            rng = np.random.Generator(np.random.PCG64(97001 + 100 * d + i // 6))
            names = rng.permutation(6)
            shift = rng.permutation(6)[i % 6]
            arms = [ARMS[names[(v + shift) % 6]] for v in (0, 1, 5, 2, 4, 3)]
            yield TASKS[d], 391000 + 1000 * d + i, arms


def _stages(task, arm, bits):
    """Rebuild every decision using only the observed correctness prefix."""
    _, _, one, first, bypass, second = RULES[task]
    counts = []
    if arm == "one":
        counts.append(int(bits[:3584].sum()))
        if counts[0] <= one:
            return 3584, counts
    if arm == "pair":
        counts.append(int(bits[:2560].sum()))
        if counts[0] <= first:
            return 2560, counts
        if counts[0] <= bypass:
            _require(len(bits) >= 4096, "Missing second look")
            counts.append(int(bits[:4096].sum()))
            if counts[1] <= second:
                return 4096, counts
    _require(len(bits) == N, "Missing full verification")
    return N, [*counts, int(bits.sum())]


def _receipt(row, task, seed, arm):
    _require(isinstance(row, dict) and row.keys() == ROW_KEYS, "Invalid receipt fields")
    _integers(row, ("wall_ns", "audit_ns", "seed", "stop", "images", "secondary", "final_correct"))
    _require((row["task"], row["seed"], row["arm"]) == (task, seed, arm), "Wrong roster")
    _require(row["wall_ns"] > 0 and row["audit_ns"] > 0, "Invalid clock")
    _require(type(row["solved"]) is bool and 0 <= row["secondary"] <= 2000, "Invalid outcome")
    weights = _packed(row["weights"], 256)
    final = _unpack(row["final_bits"], N)
    _require(row["final_correct"] == int(final.sum()), "Invalid terminal count")
    start, target = RULES[task][:2]
    grid = [*range(start, 240, 20 if arm == "stride" else 10), 240]
    checks = row["checks"]
    _require(isinstance(checks, list) and 0 < len(checks) <= len(grid), "Invalid check list")
    _require(
        row["stop"] == grid[len(checks) - 1] and (row["solved"] or row["stop"] == 240), "Wrong stop"
    )
    sizes = {"one": (3584, N), "pair": (2560, 4096, N)}.get(arm, (N,))
    order = np.arange(N)
    if arm in ("one", "pair"):
        order = np.random.Generator(np.random.PCG64(seed + 600000)).permutation(N)
    observations = {}
    for i, check in enumerate(checks):
        _require(isinstance(check, dict) and check.keys() == CHECK_KEYS, "Invalid check fields")
        _integers(check, ("step", "images", "count"))
        n = check["images"]
        _require(check["step"] == grid[i] and n in sizes, "Invalid schedule or size")
        bits = _unpack(check["bits"], n)
        size, stages = _stages(task, arm, bits)
        _require(size == n, "Invalid screening exit")
        _require(
            isinstance(check["stages"], list)
            and all(type(v) is int for v in check["stages"])
            and stages == check["stages"]
            and check["count"] == stages[-1],
            "Invalid cumulative counts",
        )
        hit = n == N and stages[-1] >= target
        _require(hit == (i == len(checks) - 1 and row["solved"]), "Incorrect hit or stop")
        observations[grid[i]] = (order[:n], bits)
    _require(sum(check["images"] for check in checks) == row["images"], "Image count mismatch")
    return weights, final, observations


def audit(rows):
    """Reject malformed records. Report legitimate misses separately from inconsistencies."""
    _require(isinstance(rows, list) and len(rows) == 36 * 2 * 6, "Incomplete roster")
    conflicts, first_misses, terminal_misses = [], [], []
    compared = 0
    for block, (task, seed, arms) in enumerate(_roster()):
        target = RULES[task][1]
        seen, endpoints, checks, outcomes = {}, {}, {}, {}
        for j, arm in enumerate(arms):
            row = rows[6 * block + j]
            weights, final, records = _receipt(row, task, seed, arm)
            checks[arm] = records
            stop = row["stop"]
            outcomes[arm] = (stop, row["solved"])
            endpoint = (weights, row["secondary"], final.tobytes())
            if endpoint != endpoints.setdefault(stop, endpoint):
                conflicts.append([task, seed, arm, stop, "terminal state mismatch"])
            ids, bits = records[stop]
            if len(ids) < N and row["final_correct"] >= target and np.array_equal(bits, final[ids]):
                terminal_misses.append([task, seed, arm, stop])
            # Every repeated correctness position is compared with its first observation.
            for step, (ids, bits) in [*records.items(), (stop, (np.arange(N), final))]:
                if step not in seen:
                    seen[step] = np.full(N, -1, dtype=np.int8)
                ref = seen[step]
                known = ref[ids] != -1
                compared += int(known.sum())
                if np.any(known & (ref[ids] != bits)):
                    conflicts.append([task, seed, arm, step, "prediction mismatch"])
                ref[ids[~known]] = bits[~known]
        if not outcomes["legacy"] == outcomes["fast"] == outcomes["twin"]:
            conflicts.append([task, seed, "control outcome mismatch"])
        first, solved = outcomes["fast"]
        if solved:
            full = checks["fast"][first][1]
            for arm in ("one", "pair"):
                if first in checks[arm]:
                    ids, bits = checks[arm][first]
                    if len(ids) < N and np.array_equal(bits, full[ids]):
                        first_misses.append([task, seed, arm, first])
    return dict(
        passed=not conflicts,
        conflicts=conflicts,
        matched_positions_checked=compared,
        first_hit_misses=first_misses,
        terminal_misses=terminal_misses,
    )
