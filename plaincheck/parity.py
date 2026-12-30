"""Synthetic 20-step accuracy diagnostic for alternate MPS AdamW implementations."""

import json
import os

import torch
from packed import OPTIONS, Packed, vector
from training import network


def path(width, kind, x, y):
    torch.manual_seed(8512 + width)
    net = network("plain", width).to("mps")
    opt = (
        Packed(net)
        if kind == "packed"
        else torch.optim.AdamW(
            net.parameters(), **OPTIONS, **({kind: True} if kind != "default" else {})
        )
    )
    rows = []
    for j in range(20):
        batch = slice(j * 64, (j + 1) * 64)
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(x[batch]), y[batch]).backward()
        opt.step()
        rows.append(vector(p.detach() for p in net.parameters()).cpu())
    return torch.stack(rows)


def compare(width):
    torch.manual_seed(14100 + width)
    x = torch.rand(1280, 3, 32, 32).mul_(2).sub_(1).to("mps")
    y = (torch.arange(1280) % width).to("mps")
    ref = path(width, "default", x, y)
    answers = {}
    for kind in ("packed", "foreach", "fused"):
        try:
            other = path(width, kind, x, y)
        except (TypeError, RuntimeError, NotImplementedError) as exc:
            if kind == "packed":
                raise
            answers[kind] = {"error": type(exc).__name__, "message": str(exc).splitlines()[0][:150]}
            continue
        different = (ref.view(torch.int32) != other.view(torch.int32)).sum(1)
        answers[kind] = {
            "differences": different.tolist(),
            "max_abs": float((ref - other).abs().max()),
        }
    return answers


if __name__ == "__main__":
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("Require native MPS")
    torch.set_num_threads(1)
    data = {"torch": str(torch.__version__), "comparisons": {k: compare(k) for k in (100, 200)}}
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
