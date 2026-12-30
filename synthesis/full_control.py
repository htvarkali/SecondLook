"""Factorial test for a future residual control on entirely artificial batches."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from packed import OPTIONS, Packed, assert_parity, vector
from run_plain import wide_score
from run_sync import score
from training import network

ARMS = ("native512", "native6000", "packed512", "packed6000")


def run(width, seed, arm, batches, panel):
    torch.mps.synchronize()
    tick = perf_counter_ns()
    torch.manual_seed(seed)
    net = network("residual", width).to("mps")
    opt = (
        Packed(net) if arm.startswith("packed") else torch.optim.AdamW(net.parameters(), **OPTIONS)
    )
    read = wide_score if arm.endswith("6000") else score
    trace = []
    x, y = batches
    losses = []
    for i in range(30):
        net.train()
        opt.zero_grad()
        sl = slice(64 * i, 64 * (i + 1))
        loss = torch.nn.functional.cross_entropy(net(x[sl]), y[sl])
        losses.append(loss.detach())
        loss.backward()
        opt.step()
        if (i + 1) % 10 == 0:
            with torch.inference_mode():
                net.eval()
                bits = read(net, panel, 0, 6000)
                trace.append(np.packbits(bits).tobytes())
    torch.mps.synchronize()
    ns = perf_counter_ns() - tick
    if not torch.isfinite(torch.stack(losses)).all().item():
        raise ArithmeticError("Nonfinite update")
    weights = vector(p.detach() for p in net.parameters()).cpu().numpy()
    return dict(
        head=width,
        seed=seed,
        method=arm,
        ns=ns,
        weights=hashlib.sha256(weights.tobytes()).hexdigest(),
        scores=hashlib.sha256(b"".join(trace)).hexdigest(),
    )


def collect():
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("Native MPS only")
    torch.set_num_threads(1)
    rows = []
    for width in (100, 200):
        torch.manual_seed(801301 + width)

        def inputs(n):
            return (
                torch.rand(n, 3, 32, 32).mul_(2).sub_(1).to("mps"),
                torch.randint(width, (n,)).to("mps"),
            )

        train = inputs(1920)
        panel = inputs(6000)
        assert_parity(
            network("residual", width).to("mps"), network("residual", width).to("mps"), *train
        )
        methods = list(ARMS)
        random.Random(width + 79123).shuffle(methods)
        for i in range(-1, 8):
            order = methods if i < 4 else methods[::-1]
            j = i % 4
            block = []
            for slot, method in enumerate(order[j:] + order[:j]):
                block.append(
                    dict(run(width, 851000 + width + i, method, train, panel), position=slot)
                )
            if len({(z["scores"], z["weights"]) for z in block}) != 1:
                raise ValueError("Weights or predictions diverged")
            if i >= 0:
                rows.extend(block)
    return dict(rows=rows, torch=str(torch.__version__))


def report(data):
    rows = data["rows"]
    if len(rows) != 64:
        raise ValueError("Incomplete run")
    print("""# Does the residual baseline also benefit from packing?

Engineering diagnostic only. On synthetic inputs, measure the same residual architecture with stock and packed AdamW, each combined with full validation in 512-image chunks or one 6,000-image batch. Every attempt performs 30 updates and three full validations. No rejection, early stopping, learning target or real benchmark examples. The clock includes initialization, optimizer setup, training and the three full checks. It excludes data creation and the final digest audit.

| Outputs | Optimizer and validation batch | Mean ms | Paired aggregate saving vs native 512 | Blocks faster |
|---|---|---:|---:|---:|""")
    for width in (100, 200):
        times = {a: [] for a in ARMS}
        for i in range(8):
            group = [r for r in rows if r["head"] == width and r["seed"] == 851000 + width + i]
            if (
                len(group) != 4
                or {r["method"] for r in group} != set(ARMS)
                or len({(r["weights"], r["scores"]) for r in group}) != 1
                or min(r["ns"] for r in group) <= 0
            ):
                raise ValueError("Bad block")
            for r in group:
                times[r["method"]].append(r["ns"])
        ref = times[ARMS[0]]
        for arm, vals in times.items():
            pos = [x["position"] for x in rows if x["method"] == arm and x["head"] == width]
            if sorted(pos) != [0, 0, 1, 1, 2, 2, 3, 3]:
                raise ValueError("Unbalanced position")
            print(
                f"| {width} | {arm} | {sum(vals) / 8e6:.3f} | {100 * (1 - sum(vals) / sum(ref)):.2f}% | {sum(v < b for v, b in zip(vals, ref))}/8 |"
            )
    print("""
Each width had one warm-up per arm and eight timed blocks. The order rotates in both directions, placing every method twice in each position. Each block matches initialization, labels and inputs. The terminal parameter bytes and packed correctness vectors agree across all four methods. The separate synthetic parity check also tested parameters and both AdamW moments after each of 20 updates.

These timings are specific to a high validation frequency and one device. Agreement on synthetic data cannot establish parity on other checkpoints. The next live trial would need a separately frozen implementation, equivalent optimization in the screening arms, real validation decisions and end-to-end measurements. No saving here can be added to, or subtracted from, an earlier live result.""")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--measure", action="store_true")
    a = p.parse_args()
    if a.measure:
        print(json.dumps(collect(), indent=2, sort_keys=True))
    else:
        report(json.loads(Path(__file__).with_name("full_control.json").read_bytes()))
