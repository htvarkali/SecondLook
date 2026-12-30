"""Synthetic validation paths. Each block uses a common permutation per head."""

import json
import os
import random
from time import perf_counter_ns

import numpy as np
import torch
from run_plain import gather, wide_score
from training import network

LENGTHS = (1536, 2560, 3584)
MODES = [("direct", 6000, False)] + [
    (tag, n, c) for tag in ("eager", "deferred") for n in LENGTHS for c in (False, True)
]


@torch.inference_mode()
def measure(width):
    torch.manual_seed(780100 + width)
    net = network("plain", width).to("mps").eval()
    panel = (
        torch.rand(6000, 3, 32, 32).mul_(2).sub_(1).to("mps"),
        (torch.arange(6000) % width).to("mps"),
    )
    ref = wide_score(net, panel, 0, 6000)
    rows = []
    for block in range(-1, len(MODES)):
        order_modes = MODES.copy()
        random.Random(901000 + width).shuffle(order_modes)
        for position, (mode, n, finish) in enumerate(order_modes[block:] + order_modes[:block]):
            rng = np.random.default_rng(902000 + width + block)
            torch.mps.synchronize()
            tick = perf_counter_ns()
            if mode == "direct":
                bits = wide_score(net, panel, 0, 6000)
            else:
                idx = rng.permutation(6000)
                data = gather(panel, idx[:n] if mode == "deferred" else idx)
                bits = wide_score(net, data, 0, n)
                count = int(bits.sum())
                if finish:
                    suffix = (
                        wide_score(net, gather(panel, idx[n:]), 0, 6000 - n)
                        if mode == "deferred"
                        else wide_score(net, data, n, 6000)
                    )
                    bits = np.concatenate((bits, suffix))
            if finish or mode == "direct":
                count = int(bits.sum())
            np.packbits(bits, bitorder="big").tobytes().hex()
            torch.mps.synchronize()
            ns = perf_counter_ns() - tick
            expected = ref if mode == "direct" else ref[idx]
            if not np.array_equal(bits, expected[: len(bits)]) or count != int(bits.sum()):
                raise ValueError("Score mismatch")
            if block >= 0:
                rows.append(
                    dict(
                        width=width,
                        block=block,
                        position=position,
                        mode=mode,
                        n=n,
                        finish=finish,
                        ns=ns,
                    )
                )
    return rows


if __name__ == "__main__":
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("Expected native MPS")
    torch.set_num_threads(1)
    print(
        json.dumps(
            dict(torch=str(torch.__version__), rows=measure(100) + measure(200)),
            indent=2,
            sort_keys=True,
        )
    )
