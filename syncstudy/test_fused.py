"""Synthetic checks for the FP32 row classifier, including slice offsets."""

import unittest

import numpy as np
import torch
from fused import classify, read_bits


@unittest.skipUnless(torch.backends.mps.is_available(), "Apple MPS required")
class MetalTests(unittest.TestCase):
    def test_order_and_special_values(self):
        for width in (100, 200):
            x = torch.full((22, width), -2.0)
            y = torch.zeros(22, dtype=torch.int64)
            x[0:2, :] = 5.0
            y[1] = 1
            x[2:4, :2] = torch.tensor([-0.0, 0.0])
            y[3] = 1
            x[4:6, :2] = torch.tensor([0.0, 1e-45])
            y[5] = 1
            x[6:8, :2] = torch.tensor([-1e-45, 0.0])
            y[7] = 1
            x[8, -1] = float("nan")
            x[9, 4] = float("inf")
            x[10, 1] = -float("inf")
            y[11] = -1
            y[12] = width
            x[13, :2] = torch.tensor([-1.0, -0.5])
            y[13] = 1
            x[14:, :] = -torch.finfo(torch.float32).max
            x[14:, -1] = torch.finfo(torch.float32).max
            y[14:] = width - 1
            out = (x.argmax(1) == y).byte()
            out[8:13] = 2
            code = classify(x.to("mps"), y.to("mps"))
            np.testing.assert_array_equal(code.cpu().numpy(), out.numpy())
            with self.assertRaises(ValueError):
                read_bits(code)

    def test_offset_views(self):
        generator = torch.Generator().manual_seed(130645)
        for width in (100, 200):
            x = torch.randn((6010, width), generator=generator)
            y = torch.randint(0, width, (6010,), generator=generator)
            y[::3] = x[::3].argmax(1)
            expected = (x.argmax(1) == y).numpy()
            gx, gy = x.to("mps"), y.to("mps")
            for n in (1, 368, 512, 1024, 1536, 3584, 6000):
                s = slice(7, 7 + n)
                np.testing.assert_array_equal(read_bits(classify(gx[s], gy[s])), expected[s])

    def test_guard(self):
        x = torch.zeros((2, 100), device="mps")
        y = torch.zeros(2, dtype=torch.int64, device="mps")
        for logits, labels in [
            (x.half(), y),
            (x, y.int()),
            (x, y[:1]),
            (x[:0], y[:0]),
            (x[:, ::2], y),
        ]:
            with self.assertRaises(ValueError):
                classify(logits, labels)
