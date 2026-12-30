"""Exploratory timings for a conditional one-prefix bound, no model training."""

import json
import os
import random
from time import perf_counter_ns

import numpy as np
import torch
from run_plain import wide_score
from training import network

GRID = tuple(range(512, 6000, 512))


@torch.inference_mode()
def measure(width):
    torch.manual_seed(91300 + width)
    net = network("plain", width).to("mps").eval()
    panel = (
        torch.rand(6000, 3, 32, 32).mul_(2).sub_(1).to("mps"),
        (torch.arange(6000) % width).to("mps"),
    )
    ref = wide_score(net, panel, 0, 6000)
    rows = []
    for block in range(-1, 12):
        modes = [(6000, False)] + [(n, flag) for n in GRID for flag in (False, True)]
        random.Random(81400 + width + block).shuffle(modes)
        for n, finish in modes:
            torch.mps.synchronize()
            tick = perf_counter_ns()
            bits = wide_score(net, panel, 0, n)
            counts = [int(bits.sum())]
            if finish:
                bits = np.concatenate((bits, wide_score(net, panel, n, 6000)))
                counts.append(int(bits.sum()))
            np.packbits(bits, bitorder="big").tobytes().hex()
            torch.mps.synchronize()
            ns = perf_counter_ns() - tick
            expected = ref
            if not np.array_equal(expected[: len(bits)], bits):
                raise ValueError("Scoring decision mismatch")
            if block >= 0:
                rows.append({"width": width, "n": n, "block": block, "finish": finish, "ns": ns})
    return rows


if __name__ == "__main__":
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("MPS only")
    torch.set_num_threads(1)
    print(
        json.dumps(
            {"torch": str(torch.__version__), "rows": measure(100) + measure(200)},
            indent=2,
            sort_keys=True,
        )
    )
