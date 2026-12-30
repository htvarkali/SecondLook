"""Synthetic validation only. Test larger forward batches and activation layout."""

import hashlib
import json
import os
import random
from time import perf_counter_ns

import torch
from fused import classify, read_bits
from training import network

BATCHES = (512, 1536, 3072, 6000)
MODES = [(b, layout) for layout in ("default", "channels_last") for b in BATCHES]


@torch.inference_mode()
def bench(width):
    torch.manual_seed(97700 + width)
    net = network("plain", width).to("mps").eval()
    x = torch.rand(6000, 3, 32, 32).mul_(2).sub_(1).to("mps")
    y = (torch.arange(6000) % width).to("mps")
    panels = {"default": x, "channels_last": x.contiguous(memory_format=torch.channels_last)}
    rows = []
    for block in range(-1, 2):
        order = MODES.copy()
        random.Random(97401 + width + block).shuffle(order)
        for i in range(1 if block < 0 else len(MODES)):
            for batch, layout in order[i:] + order[:i]:
                panel = panels[layout]
                torch.mps.synchronize()
                tick = perf_counter_ns()
                logits = torch.cat([net(panel[j : j + batch]) for j in range(0, 6000, batch)])
                bits = read_bits(classify(logits, y))
                torch.mps.synchronize()
                elapsed = perf_counter_ns() - tick
                if block < 0:
                    continue
                rows.append(
                    {
                        "width": width,
                        "batch": batch,
                        "layout": layout,
                        "ns": elapsed,
                        "logits": hashlib.sha256(logits.cpu().numpy().tobytes()).hexdigest(),
                        "bits": hashlib.sha256(bits.tobytes()).hexdigest(),
                    }
                )
    return rows


if __name__ == "__main__":
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("MPS only")
    torch.set_num_threads(1)
    print(
        json.dumps(
            {"torch": str(torch.__version__), "rows": bench(100) + bench(200)},
            sort_keys=True,
            indent=2,
        )
    )
