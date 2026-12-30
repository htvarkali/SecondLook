"""Synthetic logits microbenchmark, no network, optimization or image inputs."""

from time import perf_counter_ns

import numpy as np
import torch
from fused import classify, read_bits


def packed(x, y):
    right = x.argmax(1) == y
    bits = torch.cat((torch.isfinite(x).all().reshape(1), right)).cpu().numpy()
    if not bits[0]:
        raise ValueError("Nonfinite output")
    return bits[1:]


def fused(x, y):
    return read_bits(classify(x, y))


def double(x, y):
    if not torch.isfinite(x).all().item():
        raise ValueError("Nonfinite output")
    return (x.argmax(1) == y).cpu().numpy()


def check(width):
    x = torch.randn(6144, width)
    y = x.argmax(1)
    x[10:12, :] = 0
    y[10] = 0
    y[11] = 1
    x[10, 0] = -0.0
    x[12, 4] = torch.nan
    x[13, 23] = -torch.inf
    x[14, width - 1] = torch.inf
    y[15] = -1
    y[16] = width
    x[17, :] = -1
    x[17, :2] = torch.tensor([0.0, 1e-45])
    y[17] = 1
    x[18, :] = -2
    x[18, :2] = torch.tensor([-1e-45, 0.0])
    y[18] = 1
    out = (x.argmax(1) == y).byte()
    out[12:17] = 2
    actual = classify(x.to("mps")[7:6007], y.to("mps")[7:6007]).cpu()
    assert torch.equal(actual, out[7:6007]), torch.nonzero(actual != out[7:6007])[:15]
    try:
        read_bits(actual)
    except ValueError:
        return
    raise ValueError("Missed nonfinite output")


def main():
    rng = np.random.default_rng(1234)
    torch.manual_seed(1234)
    torch.set_num_threads(1)
    for k in (100, 200):
        check(k)
        for n in (512, 1536, 3584, 6000):
            cpu = torch.randn(n + 16, k)
            labels = torch.randint(0, k, (n + 16,))
            expected = (cpu[7 : n + 7].argmax(1) == labels[7 : n + 7]).numpy()
            x = cpu.to("mps")[7 : n + 7]
            y = labels.to("mps")[7 : n + 7]
            times = {a.__name__: [] for a in (double, packed, fused)}
            for a in (double, packed, fused):
                for _ in range(3):
                    assert np.array_equal(a(x, y), expected)
            for _ in range(32):
                for a in rng.permutation([double, packed, fused]):
                    start = perf_counter_ns()
                    out = a(x, y)
                    _ = out.sum()
                    elapsed = perf_counter_ns() - start
                    assert np.array_equal(out, expected)
                    times[a.__name__].append(elapsed / 1e6)
            print(
                k,
                n,
                {
                    key: [round(float(np.median(t)), 4), round(float(np.mean(t)), 4)]
                    for key, t in times.items()
                },
                flush=True,
            )


if __name__ == "__main__":
    main()
