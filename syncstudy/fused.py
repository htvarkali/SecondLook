"""GPU row classifier for 100/200 FP32 logits. No host read until decision."""

from functools import lru_cache

import torch

_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

inline uint ordered(uint x) {
    // Canonicalize signed zeros. No floating-point comparisons or fast-math
    // assumptions about nonfinite values or subnormal numbers.
    uint u = (x & 0x7fffffffu) == 0 ? 0u : x;
    return u ^ ((u & 0x80000000u) != 0 ? 0xffffffffu : 0x80000000u);
}

kernel void classify(device uchar *out, device const uint *scores,
                     device const long *labels, uint i [[thread_position_in_grid]]) {
    const device uint *row = scores + WIDTH * i;
    long label = labels[i];
    if (label < 0 || label >= WIDTH) {
        out[i] = 2;
        return;
    }
    uint y = uint(label), truth = ordered(row[y]);
    uint code = 0;
    for (uint j = 0; j < WIDTH; ++j) {
        uint x = row[j], key = ordered(x);
        bool invalid = (x & 0x7f800000u) == 0x7f800000u;
        bool better = key > truth || (key == truth && j < y);
        code |= invalid ? 2u : uint(better);
    }
    out[i] = code == 0u ? 1 : (code >= 2u ? 2 : 0);
}
"""


@lru_cache(maxsize=2)
def shader(width):
    if width not in (100, 200):
        raise ValueError("Unsupported logit width")
    return torch.mps.compile_shader(_SOURCE.replace("WIDTH", str(width)))


def classify(scores, labels):
    """Produce one byte per row, 0 incorrect, 1 correct, 2 invalid."""
    if not (
        scores.ndim == 2
        and scores.shape[0] > 0
        and labels.shape == (scores.shape[0],)
        and scores.dtype == torch.float32
        and labels.dtype == torch.int64
        and scores.device.type == "mps"
        and labels.device == scores.device
        and scores.is_contiguous()
        and labels.is_contiguous()
    ):
        raise ValueError("Expected contiguous FP32 logits and integer MPS labels")
    out = torch.empty(len(scores), device=scores.device, dtype=torch.uint8)
    shader(scores.shape[1]).classify(out, scores, labels)
    return out


def read_bits(codes):
    bits = codes.cpu().numpy()
    if bits.max() > 1:
        raise ValueError("Nonfinite logits or invalid labels")
    return bits
