"""Post hoc timing of forced screen paths on synthetic activations. No training or decisions."""

import argparse
import json
import os
import random
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

import numpy as np
import torch
from run_plain import gather, wide_score
from training import network

MODES = ("full", "reject", "continue", "shuffle-full", "shuffle-reject", "shuffle-continue")


@torch.inference_mode()
def measure(width):
    torch.manual_seed(9050 + width)
    net = network("plain", width).to("mps").eval()
    panel = (
        torch.rand(6000, 3, 32, 32).mul_(2).sub_(1).to("mps"),
        (torch.arange(6000) % width).to("mps"),
    )
    ref = wide_score(net, panel, 0, 6000)
    rows = []
    for block in range(-1, 4):
        modes = list(MODES)
        random.Random(81400 + width + block).shuffle(modes)
        for i in range(1 if block < 0 else 6):
            for name in modes[i:] + modes[:i]:
                rng = np.random.default_rng(66001 + width + 6 * block + i)
                shuffle = name.startswith("shuffle-")
                action = name.split("-")[-1]
                torch.mps.synchronize()
                tick = perf_counter_ns()
                order = rng.permutation(6000) if shuffle else None
                data = gather(panel, order) if shuffle else panel
                right = 6000 if action == "full" else 3584
                bits = wide_score(net, data, 0, right)
                counts = [int(bits.sum())]
                if action == "continue":
                    bits = np.concatenate((bits, wide_score(net, data, 3584, 6000)))
                    counts.append(int(bits.sum()))
                np.packbits(bits, bitorder="big").tobytes().hex()
                torch.mps.synchronize()
                ns = perf_counter_ns() - tick
                expected = ref[order] if shuffle else ref
                if not np.array_equal(expected[: len(bits)], bits):
                    raise ValueError("Scoring decision mismatch")
                if block >= 0:
                    rows.append(
                        {"width": width, "name": name, "block": block, "rotation": i, "ns": ns}
                    )
    return rows


def analyze(rows, stats):
    if len(rows) != 288:
        raise ValueError("Expected 288 observations")
    print("# How often would the screen have to reject?\n")
    print(
        "Post hoc synthetic benchmark on the same MPS device. Times include the forced scoring path and host reads. Shuffle means a fresh random permutation and full gather, without history-dependent ordering. Cached means scores in the original contiguous order with zero reordering cost. No optimizer or learning is involved. These measurements do not reproduce the conditions of the live experiment.\n"
    )
    print(
        "| Task | Order | Full ms | Reject ms | Continue ms | Break-even | Needed for 5% | Live history reject rate |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    limits = []
    for w, t in ((100, "noisy100"), (200, "tiny200")):
        values = {}
        for name in MODES:
            z = [r for r in rows if r["name"] == name and r["width"] == w]
            if (
                len(z) != 24
                or {(x["block"], x["rotation"]) for x in z}
                != {(b, i) for b in range(4) for i in range(6)}
                or min(x["ns"] for x in z) <= 0
            ):
                raise ValueError("Unexpected roster")
            values[name] = mean(x["ns"] for x in z) / 1e6
        a = stats["cells"][t]["arms"]
        k = a["packed"]["checks"]
        h = a["history"]
        if k != h["checks"] or a["packed"]["updates"] != h["updates"]:
            raise ValueError("Use matched checks only")
        rate = (6000 * k - h["images"]) / (2416 * k)
        goal = 0.05 * a["packed"]["wall_ns"] / (k * 1e6)
        for label, pre in (("Cached", ""), ("Shuffle", "shuffle-")):
            f, r, c = values["full"], values[pre + "reject"], values[pre + "continue"]
            if c <= r:
                raise ValueError("No positive difference between full completion and rejection")
            hits = a["packed"]["solves"]
            wall = a["packed"]["wall_ns"] / 1e6
            if not (0 < hits < k and r < f < c):
                raise ValueError("Recheck assumptions")
            forced = 100 * (k * f - (k - hits) * r - hits * c) / wall
            oracle = 100 * (k - hits) * (f - r) / wall
            limits.append(
                f"| {t} | {label} | {k - hits}/{k} | {forced:.3f}% | {oracle:.3f}% | {f - 0.05 * wall / (k - hits):.3f} |"
            )
            br = (c - f) / (c - r)
            req = (c - f + goal) / (c - r)
            print(
                f"| {t} | {label} | {f:.3f} | {r:.3f} | {c:.3f} | {100 * br:.1f}% | {100 * req:.1f}% | {100 * rate:.1f}% |"
            )
        print(f"| {t} | Shuffled full alone | {values['shuffle-full']:.3f} | — | — | — | — | — |")
    print(
        "\nThe reference F always uses the original contiguous full panel. A forced early exit R scores 3,584 images. A continuation C scores 3,584 then 2,416. Under a constant additive price, the expected check cost is C − p(C − R). Break-even against full is (C − F)/(C − R). For 5% savings add 5% of the measured packed wall time divided by the number of checks to the numerator. Values above 100% are infeasible under this model. A negative break-even requires no rejections.\n"
    )
    print("## A conditional upper bound\n")
    print(
        "Let W be the packed full wall time with K checks and H hits. Preserve the first hit of every start. At least H checks must complete. Even with perfect decisions, a screen used at every check costs at least (K − H)R + HC under these constant prices. Its saving is bounded by [KF − (K − H)R − HC]/W. If an oracle can send hits straight to full evaluation, replace C by F. The more generous ceiling becomes (K − H)(F − R)/W. This also bounds a rule that chooses freely between the same one-prefix screen and full evaluation whenever R < F < C.\n"
    )
    print(
        "| Task | Order | Most early exits | Always screen ceiling | Oracle bypass ceiling | Max exit ms for 5% with oracle |"
    )
    print("|---|---|---:|---:|---:|---:|")
    print("\n".join(limits))
    print(
        "\nThe last column is F − 0.05W/(K − H). These are plug-in bounds conditional on the synthetic mean prices and the observed schedule. They do not bound a different prefix size, other kernels, overlapping work, different devices or different training paths. Sampling error in the estimated prices can change the conclusion.\n"
    )
    print(
        "We rotate all six modes six times in each of four shuffled blocks per width, after warm-up. All bits must agree with the canonical predictions at the corresponding IDs. A cached contiguous panel is an optimistic price comparison only. History requires fresh random sampling, and a fixed reused order would change that guarantee. The loop excludes training overlap, priority selection and policy logic. Treat these as diagnostic thresholds, never as adjusted trial results."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure", action="store_true")
    args = p.parse_args()
    if args.measure:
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
    else:
        here = Path(__file__).resolve().parent
        analyze(
            json.loads((here / "stage_cost.json").read_bytes())["rows"],
            json.loads((here / "results/analysis.json").read_bytes()),
        )
