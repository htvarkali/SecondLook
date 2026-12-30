"""Development-only full-pass microbenchmark on synthetic inputs. No image archives or training."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from training import network

ROUNDS = 32
ARMS = ("single", "many", "packed_single", "packed_many")


def inspect_panel(net, panel, arm, classes):
    """Force every intermediate decision to continue. Transfer the same correctness bits."""
    x, y = panel
    many = arm.endswith("many")
    packed = arm.startswith("packed")
    grid = list(range(512 if classes == 100 else 1024, 6000, 512)) if many else [3584]
    count = 0
    left = 0
    masks = []
    with torch.inference_mode():
        for right in [*grid, 6000]:
            scores = torch.cat([net(x[i : min(i + 512, right)]) for i in range(left, right, 512)])
            if packed:
                # Transfer a validity bit and all correctness bits with one synchronization.
                correct = scores.argmax(dim=1) == y[left:right]
                data = torch.cat([torch.isfinite(scores).all().reshape(1), correct]).cpu().numpy()
                ok, bits = data[0], data[1:]
            else:
                ok = torch.isfinite(scores).all().item()
                bits = (scores.argmax(dim=1) == y[left:right]).cpu().numpy()
            if not ok:
                raise ValueError("Nonfinite output")
            count += int(bits.sum())
            masks.append(bits)
            if right < 6000 and count <= -1:
                break
            left = right
    return np.packbits(np.concatenate(masks), bitorder="big").tobytes().hex()


def synthetic(classes):
    torch.manual_seed(765000 + classes)
    model = network("plain", classes).to("mps").eval()
    x = 2 * torch.rand(6000, 3, 32, 32) - 1
    return model, (x.to("mps"), (torch.arange(6000) % classes).to("mps"))


def order(d):
    rng = np.random.default_rng(80019 + d)
    for block in range(ROUNDS // 4):
        perm = rng.permutation(4)
        for shift in rng.permutation(4):
            yield [ARMS[perm[(v + shift) % 4]] for v in (0, 1, 3, 2)]


def measure(out):
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("Requires Apple MPS with fallback off")
    torch.set_num_threads(1)
    panels = {k: synthetic(k) for k in (100, 200)}
    plans = {k: list(order(d)) for d, k in enumerate(panels)}
    expected = {}
    for classes, (model, panel) in panels.items():
        for arm in ARMS:
            bits = inspect_panel(model, panel, arm, classes)
            if bits != expected.setdefault(classes, bits):
                raise ValueError("Warmup mismatch")
    with out.open("x") as f:
        for i in range(ROUNDS):
            for classes in (100, 200) if i % 2 == 0 else (200, 100):
                model, panel = panels[classes]
                for arm in plans[classes][i]:
                    torch.mps.synchronize()
                    start = perf_counter_ns()
                    bits = inspect_panel(model, panel, arm, classes)
                    torch.mps.synchronize()
                    elapsed = perf_counter_ns() - start
                    row = dict(
                        classes=classes,
                        round=i,
                        arm=arm,
                        ns=elapsed,
                        bits_sha256=hashlib.sha256(bytes.fromhex(bits)).hexdigest(),
                    )
                    f.write(json.dumps(row, sort_keys=True) + "\n")
                    f.flush()
                    if bits != expected[classes]:
                        raise ValueError("Correctness mismatch")


def analyze(path):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    plans = {k: list(order(d)) for d, k in enumerate((100, 200))}
    roster = [
        (i, k, a)
        for i in range(ROUNDS)
        for k in ((100, 200) if i % 2 == 0 else (200, 100))
        for a in plans[k][i]
    ]
    if [(r["round"], r["classes"], r["arm"]) for r in rows] != roster:
        raise ValueError("Unexpected roster")
    for classes in plans:
        part = [r for r in rows if r["classes"] == classes]
        if len(set(r["bits_sha256"] for r in part)) != 1 or any(r["ns"] <= 0 for r in part):
            raise ValueError("Mismatch")
        clocks = {(r["round"], r["arm"]): r["ns"] / 1e6 for r in part}
        for prefix in ("", "packed_"):
            single = np.array([clocks[i, prefix + "single"] for i in range(ROUNDS)])
            multi = np.array([clocks[i, prefix + "many"] for i in range(ROUNDS)])
            delta = (multi - single) / (10 if classes == 100 else 9)
            print(
                classes,
                prefix or "standard",
                *[
                    round(float(x), 4)
                    for x in (
                        single.mean(),
                        multi.mean(),
                        delta.mean(),
                        median(delta),
                        *np.quantile(delta, [0.25, 0.75]),
                    )
                ],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    if args.measure:
        measure(args.path)
    analyze(args.path)
