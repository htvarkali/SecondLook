"""Show all matched shared masks. The horizontal reference allows separate masks."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def draw(post, diagnostic, out):
    with (post / "roster.csv").open() as f:
        rows = list(csv.DictReader(f))
    summary = json.loads((post / "summary.json").read_bytes())
    rulebook = json.loads(diagnostic.read_bytes())
    navy, gray, teal, orange = "#132E47", "#5A7188", "#007968", "#BD5025"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.9), layout=None)
    fig.subplots_adjust(left=0.085, right=0.98, bottom=0.2, top=0.73, wspace=0.205)
    for i, (task, label) in enumerate(
        [("noisy100", "Noisy CIFAR-100"), ("tiny200", "Tiny ImageNet · 32 × 32")]
    ):
        row = summary["tasks"][task]["mixture"]
        rules = rulebook[task]["rule"]
        w = rules["other_ticks"] / rules["ticks"]
        shared = np.zeros(2048)
        active = np.zeros(2048, dtype=int)
        filtered = [r for r in rows if r["task"] == task]
        if len(filtered) != 4096:
            raise ValueError("Missing mask")
        for record in filtered:
            mask = int(record["mask"])
            shared[mask] += float(record["control_net"]) * (
                w if record["component"] == "other" else 1 - w
            )
            active[mask] |= int(record["active_mask"])
        if abs(shared.max() - row["best_shared_hindsight_control_net"]) > 1e-6:
            raise ValueError("Shared maximum mismatch")
        ax = axes[i]
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE6EA", linewidth=0.7)
        x = np.array([int(v).bit_count() for v in active])
        jitter = np.random.default_rng(183 + i).uniform(-0.22, 0.22, len(x))
        ax.scatter(x + jitter, shared / 36, s=9, alpha=0.25, color=gray, edgecolors="none")
        ax.axhline(row["adaptive_control_net"] / 36, color=teal, lw=2.1, zorder=4)
        ax.axhline(row["hindsight_control_net"] / 36, color=orange, ls="--", lw=1.7, zorder=3)
        ax.set_xticks(range(0, x.max() + 1))
        ax.set_xlim(-0.6, x.max() + 0.6)
        ax.margins(y=0.12)
        ax.set_title(label, loc="left", fontsize=14, pad=10, color=navy, fontweight="semibold")
        ax.tick_params(length=0, labelsize=10, labelcolor=gray, pad=6)
        ax.set_xlabel("Enabled prefixes in the mask", labelpad=8, color=navy, fontsize=11)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Net image equivalents per start", color=navy, labelpad=10, fontsize=11)
    fig.text(
        0.048,
        0.926,
        "Can adaptive reads beat a fixed schedule?",
        fontsize=20,
        weight="bold",
        color=navy,
    )
    handles = [
        Line2D(
            [],
            [],
            color=gray,
            marker="o",
            markersize=6,
            linestyle="None",
            label="Shared mask across components",
        ),
        Line2D(
            [], [], color=orange, linestyle="--", lw=2, label="Best separate masks in hindsight"
        ),
        Line2D([], [], color=teal, lw=2.2, label="Adaptive reads"),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.04, 0.89),
        frameon=False,
        ncol=3,
        labelcolor=navy,
        fontsize=11,
    )
    fig.text(
        0.047,
        0.039,
        "Conditional estimates on 36 reused starts per task. Higher is better. Horizontal jitter separates masks. Tiny has duplicate schedules.",
        color=gray,
        fontsize=10.5,
    )
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    draw(root / "post", root.parent / "late/diagnostic.json", args.out)
