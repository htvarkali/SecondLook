"""Independent offline audit of the late-start experiment. No launcher dependencies."""

import re

import numpy as np

TASKS = ("noisy100", "tiny200")
ARMS = ("tail", "twin", "screen", "stride")
N = 6000
ROW_KEYS = {
    "task",
    "seed",
    "arm",
    "stop",
    "solved",
    "wall_ns",
    "setup_ns",
    "update_ns",
    "validation_ns",
    "audit_ns",
    "images",
    "secondary",
    "target",
    "final_correct",
    "final_bits",
    "weights",
    "checks",
}
CHECK_KEYS = {"step", "images", "ns", "count", "stages", "bits"}
CLOCKS = ("setup_ns", "update_ns", "validation_ns", "audit_ns", "wall_ns")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integers(record, fields):
    _require(all(type(record.get(k)) is int for k in fields), "Missing or noninteger field")


def _packed(word, length):
    _require(
        isinstance(word, str) and len(word) == length // 4 and re.fullmatch("[0-9a-fA-F]+", word),
        "Invalid packed bits or weight digest",
    )
    return bytes.fromhex(word)


def _unpack(word, length):
    return np.unpackbits(np.frombuffer(_packed(word, length), dtype=np.uint8), bitorder="big")


def _roster():
    for i in range(16):
        for d in (i % 2, 1 - i % 2):
            rng = np.random.Generator(np.random.PCG64(75300 + 10 * d + i // 4))
            labels = rng.permutation(4)
            shift = rng.permutation(4)[i % 4]
            order = [ARMS[labels[(v + shift) % 4]] for v in (0, 1, 3, 2)]
            yield TASKS[d], 281000 + 1000 * d + i, order


def _policy(task, p):
    _require(isinstance(p, dict), "Invalid policy")
    _integers(p, ("start", "target", "prefix", "cutoff"))
    _require(
        p["start"] in range(10, 241, 10)
        and (120 if task == "noisy100" else 60) <= p["target"] <= N
        and p["prefix"] in range(512, 4097, 512)
        and -1 <= p["cutoff"] < min(p["target"], p["prefix"]),
        "Invalid policy values",
    )


def _receipt(row, task, seed, arm, p):
    _require(isinstance(row, dict) and row.keys() == ROW_KEYS, "Invalid receipt fields")
    _integers(row, (*CLOCKS, "seed", "stop", "target", "images", "secondary", "final_correct"))
    _require((row["task"], row["seed"], row["arm"]) == (task, seed, arm), "Wrong roster")
    _require(
        row["target"] == p["target"]
        and type(row["solved"]) is bool
        and 0 <= row["secondary"] <= 2000,
        "Invalid endpoint",
    )
    _require(
        all(row[k] > 0 for k in CLOCKS)
        and row["setup_ns"] + row["update_ns"] + row["validation_ns"] <= row["wall_ns"],
        "Invalid clocks",
    )
    weights = _packed(row["weights"], 256)
    final = _unpack(row["final_bits"], N)
    _require(row["final_correct"] == int(final.sum()), "Invalid final count")
    grid = list(range(p["start"], 240, 20 if arm == "stride" else 10)) + [240]
    checks = row["checks"]
    _require(isinstance(checks, list) and 0 < len(checks) <= len(grid), "Invalid checks")
    _require(
        row["stop"] == grid[len(checks) - 1] and (row["solved"] or row["stop"] == 240),
        "Wrong stop",
    )
    order = np.arange(N)
    if arm == "screen":
        order = np.random.Generator(np.random.PCG64(seed + 500000)).permutation(N)
    observations = []
    for offset, check in enumerate(checks):
        _require(isinstance(check, dict) and check.keys() == CHECK_KEYS, "Invalid check fields")
        _integers(check, ("step", "images", "count", "ns"))
        length = check["images"]
        _require(
            check["step"] == grid[offset]
            and check["ns"] > 0
            and (length == N or (arm == "screen" and length == p["prefix"])),
            "Invalid check schedule or size",
        )
        bits = _unpack(check["bits"], length)
        counts = [int(bits.sum())]
        if arm == "screen":
            prefix = int(bits[: p["prefix"]].sum())
            _require((prefix <= p["cutoff"]) == (length < N), "Wrong screen exit")
            if length == N:
                counts.insert(0, prefix)
        _require(
            isinstance(check["stages"], list)
            and all(type(c) is int for c in check["stages"])
            and check["stages"] == counts
            and check["count"] == counts[-1],
            "Invalid staged counts",
        )
        hit = length == N and counts[-1] >= p["target"]
        _require(hit == (offset == len(checks) - 1 and row["solved"]), "Incorrect hit or stop")
        observations.append((check["step"], order[:length], bits))
    _require(
        sum(z["ns"] for z in checks) == row["validation_ns"]
        and sum(z["images"] for z in checks) == row["images"],
        "Work or time mismatch",
    )
    return weights, final, observations


def audit(rows, policies):
    """Raise on malformed logs. Count each repeated position against its first observation."""
    _require(isinstance(rows, list) and len(rows) == 128, "Incomplete roster")
    _require(isinstance(policies, dict) and policies.keys() == set(TASKS), "Invalid policies")
    for task in TASKS:
        _policy(task, policies[task])
    conflicts, terminal_misses = [], []
    compared = 0
    for block, (task, seed, arms) in enumerate(_roster()):
        observed, endpoints = {}, {}
        controls = []
        for index, arm in enumerate(arms):
            row = rows[4 * block + index]
            weights, final, checks = _receipt(row, task, seed, arm, policies[task])
            tag = [task, seed, arm]
            stop = row["stop"]
            endpoint = (weights, row["secondary"], final.tobytes())
            if endpoint != endpoints.setdefault(stop, endpoint):
                conflicts.append([*tag, stop, "terminal state mismatch"])
            if arm in ("tail", "twin"):
                controls.append((stop, row["solved"]))
            # Terminal audit is always canonical, including after a rejected prefix.
            _, ids, last = checks[-1]
            if (
                len(ids) < N
                and row["final_correct"] >= row["target"]
                and np.array_equal(last, final[ids])
            ):
                terminal_misses.append(tag)
            for step, ids, bits in [*checks, (stop, np.arange(N), final)]:
                if step not in observed:
                    observed[step] = np.full(N, -1, dtype=np.int8)
                seen = observed[step]
                known = seen[ids] != -1
                compared += int(known.sum())
                if np.any(known & (seen[ids] != bits)):
                    conflicts.append([*tag, step, "prediction mismatch"])
                seen[ids[~known]] = bits[~known]
        if controls[0] != controls[1]:
            conflicts.append([task, seed, "tail/twin outcome mismatch"])
    return {
        "passed": not conflicts,
        "conflicts": conflicts,
        "terminal_misses": terminal_misses,
        "matched_positions_checked": compared,
    }
