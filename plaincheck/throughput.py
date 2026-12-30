"""Synthetic update-only diagnostic. No image data or validation in this measurement."""

import hashlib
import itertools
import json
import os
import random
from time import perf_counter_ns

import torch
from packed import OPTIONS, Packed, vector
from training import network


def attempt(width, seed, kind, x, y):
    torch.mps.synchronize()
    start = perf_counter_ns()
    torch.manual_seed(seed)
    net = network("plain", width).to("mps")
    if kind == "packed":
        opt = Packed(net)
    else:
        opt = torch.optim.AdamW(
            net.parameters(), **OPTIONS, **({"foreach": True} if kind == "foreach" else {})
        )
    losses = []
    for step in range(100):
        sl = slice(64 * step, 64 * (step + 1))
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(x[sl]), y[sl])
        losses.append(loss.detach())
        loss.backward()
        opt.step()
    torch.mps.synchronize()
    elapsed = perf_counter_ns() - start
    if not torch.isfinite(torch.stack(losses)).all().item():
        raise ValueError("Non-finite loss")
    digest = hashlib.sha256(
        vector(p.detach() for p in net.parameters()).cpu().numpy().tobytes()
    ).hexdigest()
    return {"ns": elapsed, "weights": digest, "seed": seed, "width": width, "arm": kind}


def run():
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("MPS only")
    torch.set_num_threads(1)
    arms = ("default", "foreach", "packed")
    rows = []
    for width in (100, 200):
        torch.manual_seed(90700 + width)
        x = torch.rand(6400, 3, 32, 32).mul_(2).sub_(1).to("mps")
        y = (torch.arange(6400) % width).to("mps")
        for arm in arms:
            attempt(width, 91000, arm, x, y)
        for block in range(2):
            orders = list(itertools.permutations(arms))
            random.Random(92000 + width + block).shuffle(orders)
            for i, order in enumerate(orders):
                seed = 93000 + width + block * 6 + i
                rows.extend(attempt(width, seed, a, x, y) for a in order)
    print(
        json.dumps(
            {"device": "mps", "torch": str(torch.__version__), "updates": 100, "rows": rows},
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    run()
