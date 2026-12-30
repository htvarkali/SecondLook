"""Plot the two prospective six-arm trials from their independently replayed summaries."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parent.parent
NAVY = "#142F47"
SLATE = "#486275"
SEA = "#007664"
ORANGE = "#A3411F"
GRAY = "#D3DDE3"
GROUPS = [
    (
        "replicate",
        "Residual CNN",
        [
            ("joint vs full", "Joint vs full"),
            ("joint vs fixed", "Joint vs fixed order"),
            ("joint vs pair", "Joint vs two looks"),
            ("joint vs flexible", "Joint vs flexible stop"),
            ("adaptive vs flexible", "Adaptive vs flexible stop"),
        ],
    ),
    (
        "plaincheck",
        "Plain CNN",
        [
            ("packed vs full", "Packed vs stock full"),
            ("history vs full", "History vs stock full"),
            ("history vs packed", "History vs packed full"),
            ("history vs fresh", "History vs fresh order"),
            ("fixed vs packed", "Fixed vs packed full"),
            ("flat vs full", "Flat only vs stock full"),
        ],
    ),
]


def plot(path, root=ROOT):
    sources = {
        name: json.loads((root / name / "results/analysis.json").read_bytes())["cells"]
        for name, _, _ in GROUPS
    }
    values = [0, 5]
    for name, _, keys in GROUPS:
        for cell in sources[name].values():
            for key, _ in keys:
                ci = cell["comparisons"][key]["bootstrap"]
                values.extend(
                    v
                    for v in (
                        ci["lower_pct"],
                        ci["upper_pct"],
                        cell["comparisons"][key]["savings_pct"],
                    )
                    if v is not None
                )
    xlo = 5 * math.floor((min(values) - 1) / 5)
    xhi = 5 * math.ceil((max(values) + 1) / 5)
    fig, axes = plt.subplots(1, 2, figsize=(13, 8.35))
    fig.subplots_adjust(left=0.218, right=0.925, wspace=0.33, top=0.805, bottom=0.167)
    for j, (task, label) in enumerate(
        (("noisy100", "Noisy CIFAR-100"), ("tiny200", "Tiny ImageNet at 32 × 32"))
    ):
        ax = axes[j]
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(12.05, -1.45)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="x", colors=SLATE, length=0, pad=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_title(label, loc="left", pad=16, fontsize=14, fontweight="bold", color=NAVY)
        ax.axvline(0, lw=1.3, color=SLATE)
        ax.axvline(5, lw=1.1, ls="--", color="#8294A5")
        tr = ax.get_yaxis_transform()
        for (name, group, keys), base in zip(GROUPS, (0, 6.45), strict=True):
            if j == 0:
                ax.text(
                    -0.574,
                    base - 1.04,
                    group,
                    color=NAVY,
                    weight="bold",
                    fontsize=12,
                    va="center",
                    transform=tr,
                )
            for i, (key, title) in enumerate(keys):
                y = base + i
                info = sources[name][task]["comparisons"][key]
                v = info["savings_pct"]
                lo = info["bootstrap"]["lower_pct"]
                hi = info["bootstrap"]["upper_pct"]
                color = SEA if v is not None and v >= 0 else ORANGE
                if j == 0:
                    ax.text(
                        -0.04,
                        y,
                        title,
                        ha="right",
                        va="center",
                        fontsize=11,
                        color=NAVY if i == 0 else SLATE,
                        weight="bold" if i == 0 else "normal",
                        transform=tr,
                    )
                ax.axhline(y, lw=0.7, color=GRAY, zorder=-1, alpha=0.63)
                if v is None:
                    text = "n/a"
                else:
                    text = f"{v:+.1f}%"
                    if hi is not None:
                        ax.plot(
                            [lo if lo is not None else xlo, hi],
                            [y, y],
                            color=color,
                            lw=2,
                            solid_capstyle="round",
                        )
                        if lo is None:
                            ax.scatter([xlo], [y], marker="<", s=35, color=color, clip_on=False)
                    ax.scatter(
                        [v],
                        [y],
                        s=75 if i == 0 else 45,
                        color=color,
                        edgecolors="white",
                        lw=1,
                        zorder=3,
                    )
                ax.text(
                    1.035,
                    y,
                    text,
                    ha="left",
                    va="center",
                    fontsize=10.5,
                    color=color,
                    weight="bold" if i == 0 else "normal",
                    transform=tr,
                )
        ax.axhline(4.76, color=GRAY, lw=1, xmin=-0.574 if j == 0 else 0, xmax=1.19, clip_on=False)
    fig.text(0.043, 0.935, "Where did elapsed time change?", fontsize=23, weight="bold", color=NAVY)
    fig.text(
        0.043,
        0.889,
        "Time saved per verified hit relative to the second policy in each row. Positive values favor the first policy.",
        fontsize=12.1,
        color=SLATE,
    )
    fig.text(
        0.043,
        0.075,
        "Dots show observed savings. Lines show paired 97.5% bootstrap intervals. The dashed line marks the 5% target.",
        fontsize=10.6,
        color=SLATE,
    )
    fig.text(
        0.043,
        0.042,
        "36 starts per task and architecture on one Apple M1. All failed starts count. The two studies have separate decision criteria.",
        fontsize=10.6,
        color=SLATE,
    )
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    plot(parser.parse_args().output)
