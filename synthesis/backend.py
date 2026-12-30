"""Same-host backend sensitivity of the validation batch choice on residual CNNs."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from training import network, sync


@torch.inference_mode()
def collect():
    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise RuntimeError("Requires native MPS and CPU")
    torch.set_num_threads(4)
    rows = []
    for width in (100, 200):
        torch.manual_seed(984200 + width)
        x = torch.rand(6000, 3, 32, 32).mul_(2).sub_(1)
        y = torch.randint(width, (6000,))
        params = network("residual", width).state_dict()
        for device in ("cpu", "mps"):
            net = network("residual", width)
            net.load_state_dict(params)
            net = net.to(device).eval()
            data = x.to(device)
            reference = None
            for block in range(-1, 6):
                for batch in (512, 6000) if block % 2 else (6000, 512):
                    sync(device)
                    tick = perf_counter_ns()
                    logits = torch.cat([net(z) for z in data.split(batch)]).cpu().numpy()
                    if not np.isfinite(logits).all():
                        raise ArithmeticError("Invalid logits")
                    pred = logits.argmax(axis=1).astype(np.uint8)
                    bits = np.packbits(pred == y.numpy())
                    sync(device)
                    elapsed = perf_counter_ns() - tick
                    if reference is None:
                        reference = pred
                    if block >= 0:
                        rows.append(
                            dict(
                                width=width,
                                device=device,
                                batch=batch,
                                block=block,
                                ns=elapsed,
                                disagree=int((pred != reference).sum()),
                                pred=pred.tobytes().hex(),
                                checks=bits.tobytes().hex(),
                            )
                        )
    return dict(torch=str(torch.__version__), threads=torch.get_num_threads(), rows=rows)


def render(data):
    rows = data["rows"]
    if len(rows) != 48:
        raise ValueError("Unexpected sample size")
    print("""# Does one large validation batch help both backends?

On a single Apple M1, both devices use the same random weights, 6,000 synthetic inputs and labels for each head. Each backend warms both paths. Six paired blocks alternate which batch size goes first. A full forward pass includes a transfer of the logits to the host, finite checks, prediction and packing. Both use the same host implementation with four PyTorch CPU threads. This differs from the Metal classifier in the [factorial test](CONTROL.md). These are validation timings only. The CPU and integrated GPU share one computer.

| Outputs | Backend | 512 ms | 6,000 ms | Aggregate saving | Faster blocks | Max prediction changes vs first 512 | Max bit changes vs first 512 |
|---:|---|---:|---:|---:|---:|---:|---:|""")
    differences = []
    for w in (100, 200):
        refs = []
        for dev in ("cpu", "mps"):
            group = [r for r in rows if (r["device"], r["width"]) == (dev, w)]
            lookup = {(r["block"], r["batch"]): r["ns"] for r in group}
            if len(lookup) != 12 or len(group) != 12 or min(lookup.values()) <= 0:
                raise ValueError("Invalid timing block")
            pred = [np.frombuffer(bytes.fromhex(r["pred"]), np.uint8) for r in group]
            bits = [
                np.unpackbits(np.frombuffer(bytes.fromhex(r["checks"]), np.uint8)) for r in group
            ]
            if any(len(v) != 6000 for v in pred + bits):
                raise ValueError("Unexpected panel")
            j = next(i for i, r in enumerate(group) if r["batch"] == 512)
            refs.append((pred[j], bits[j]))
            x, y = ([lookup[i, n] for i in range(6)] for n in (512, 6000))
            print(
                f"| {w} | {dev} | {sum(x) / 6e6:.3f} | {sum(y) / 6e6:.3f} | {100 * (1 - sum(y) / sum(x)):.2f}% | {sum(a > b for a, b in zip(x, y))}/6 | {max(int((p != pred[j]).sum()) for p in pred)} | {max(int((b != bits[j]).sum()) for b in bits)} |"
            )
        a, b = refs
        differences.append(
            f"For {w} outputs the two 512-image references differ at {int((a[0] != b[0]).sum())} predicted classes and {int((a[1] != b[1]).sum())} correctness bits."
        )
    print(
        "\n"
        + " ".join(differences)
        + " Each head uses just one network initialization and one random panel. Repeated blocks do not count as independent models. Backend comparisons are sensitive to order, contention and thermal history. No timing establishes transfer to a second physical machine."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--measure", action="store_true")
    if p.parse_args().measure:
        print(json.dumps(collect(), sort_keys=True))
    else:
        render(json.loads(Path(__file__).with_name("backend.json").read_bytes()))
