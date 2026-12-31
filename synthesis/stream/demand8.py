"""Reconstruct per-check row counts offline from the fixed evaluation attempts.

Run python -B demand8.py DATA_DIR --out demand8.json with the two cached ZIPs.
The output indexes dataset, cell, seed and arm. Lists start at the first
cadence step, count skipped Delay checks as zero and end at hit or exhaustion.
No learner outputs or row identities are written.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import report8
from engine8 import B, prepare
from panel8 import load
from study8 import ARMS, CELLS, DATASETS, STEPS, TEST
from test_engine8 import away


def dense_logits(data):
    """Streaming version of test_engine8.reference, with one panel in memory."""
    train, ty, panel, _, w0, v0 = data
    w, v = w0 / 2**20, v0 / 2**18
    inputs = panel / 64

    def relu(z):
        return np.rint(z.clip(0, 8) * 2**14) / 2**14

    for i in range(0, len(train), B):
        x = train[i:i+B] / 64
        z = x @ w
        a = relu(z)
        f = a @ v
        exp = np.exp(f - f.max(axis=1, keepdims=True))
        e = exp / exp.sum(axis=1, keepdims=True)
        e[np.arange(B), ty[i:i+B]] -= 1
        delta = -(e @ v.T) * ((z > 0) & (z < 8)) / B
        w += (64*x).T @ away(delta * 2**14).clip(-2**20, 2**20) / 2**20
        v = away((v - (a.T @ e) / (B*16)) * 2**18).clip(-2**21, 2**21) / 2**18
        yield relu(inputs @ w) @ v * 2**32


def trajectory(data, ranks):
    """Keep only per-row mistakes and any orders required by the frozen lock."""
    labels = data[3]
    ids = np.arange(len(labels))
    errors = np.empty((STEPS, len(labels)), dtype=bool)
    orders = {}
    for step, scores in enumerate(dense_logits(data), 1):
        errors[step-1] = scores.argmax(axis=1) != labels
        if step in ranks:
            truth = scores[ids, labels]
            scores[ids, labels] = -np.inf
            margin = truth - scores.max(axis=1)
            # Input rows are in original ID order, so ties retain the lower ID.
            orders[step] = np.argsort(margin, kind="stable")
    return errors, orders


def demand(errors, orders, goal, stride, lock, arm):
    role = lock["delay_arm"] if arm == "Delay" else arm
    start = lock["start"] if arm == "Delay" else 1
    tile, _, rank = lock["policies"][role]
    n = errors.shape[1]
    order = slice(None)
    seen = []
    for step in range(stride, STEPS+1, stride):
        if step < start:
            seen.append(0)
            continue
        wrong = np.flatnonzero(errors[step-1, order])
        if len(wrong) <= n-goal:
            seen.append(n)
            break
        if step == rank:
            seen.append(n)
            order = orders[step]
        elif role in ("Full", "Eager", "Dual"):
            seen.append(n)
        else:
            # Zero-based offset of the (n-goal+1)st error, through end of tile.
            cut = int(wrong[n-goal])
            seen.append(min(n, (cut // tile + 1) * tile))
    return seen


def verify(rows, counts, traces, stride, context):
    for host, row in rows.items():
        if counts != row["audit"]:
            raise ValueError(f"Dense count mismatch for {context} on {host}")
        for arm, seen in traces.items():
            run = row["runs"][arm]
            if (len(seen) * stride != (run["hit"] or STEPS)
                    or np.count_nonzero(seen) != run["checks"]
                    or sum(seen) != run["seen"]):
                raise ValueError(f"Row count mismatch for {context} {arm} on {host}")


def reconstruct(folder):
    if not __debug__:
        raise RuntimeError("Archive checks require assertions")
    pilot, records = report8.load()
    for record in records.values():
        report8.audit(record, pilot)
    result = {}
    for name in DATASETS:
        if not (folder / f"{name}.zip").is_file():
            raise FileNotFoundError(folder / f"{name}.zip")
        panel = load(folder, name, "test")
        n = len(panel[3])
        goal = (pilot[name]["pct"] * n + 99) // 100
        locks = pilot[name]["cells"]
        archived = {host: {(r["name"], r["seed"]): r for r in record[name]["rows"]}
                    for host, record in records.items()}
        result[name] = {cell: {} for cell in CELLS}
        for ordered in (False, True):
            cells = [c for c, (order, _) in CELLS.items() if order == ordered]
            ranks = {r for c in cells for _, _, r in locks[c]["policies"].values() if r}
            for seed in TEST:
                data = prepare(panel, seed, STEPS, ordered)
                errors, orders = trajectory(data, ranks)
                counts = n - errors.sum(axis=1)
                for cell in cells:
                    stride = CELLS[cell][1]
                    rows = {host: index[cell, seed] for host, index in archived.items()}
                    traces = {arm: demand(errors, orders, goal, stride, locks[cell], arm)
                              for arm in ARMS}
                    verify(rows, counts[stride-1::stride].tolist(), traces, stride,
                           f"{name} {cell} seed {seed}")
                    result[name][cell][str(seed)] = traces
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = reconstruct(args.folder)
    with args.out.open("x") as target:
        json.dump(result, target, sort_keys=True, separators=(",", ":"))
        target.write("\n")


if __name__ == "__main__":
    main()
