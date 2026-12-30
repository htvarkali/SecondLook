"""Render the paired timing contrasts from the audited summary."""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

INK = "#142945"
SOFT = "#4B637A"
TEAL = "#067268"
BLUE = "#285DB1"
ROWS = [
    ("pair vs average", "Screen vs optimized late", TEAL),
    ("pair vs legacy", "Screen vs original late", BLUE),
    ("average vs legacy", "Optimized vs original late", SOFT),
    ("one vs average", "One read vs optimized late", SOFT),
    ("stride vs average", "Half frequency vs optimized late", SOFT),
]


def render(source, dest):
    study = json.loads(Path(source).read_bytes())
    cells = study["cells"]
    bounds = [
        c["comparisons"][k]["bootstrap"][e]
        for c in cells
        for k, _, _ in ROWS
        for e in ("lower_pct", "upper_pct")
    ]
    if None in bounds:
        raise ValueError("Cannot plot a nonfinite interval")
    left = 5 * math.floor((min(*bounds, 0) - 2) / 5)
    right = 5 * math.ceil((max(*bounds, 5) + 2) / 5)
    fig = plt.figure(figsize=(12.2, 6.6), facecolor="white")
    fig.text(
        0.04, 0.93, "How much time does the screen save?", color=INK, fontsize=22, weight="bold"
    )
    fig.text(
        0.04,
        0.873,
        "Wall time per verified hit   /   36 paired starts per dataset   /   Apple M1",
        color=SOFT,
        fontsize=13,
    )
    for idx, (cell, title) in enumerate(
        zip(cells, ("Noisy CIFAR-100", "Tiny ImageNet  •  32 × 32"), strict=True)
    ):
        x0 = 0.305 + 0.342 * idx
        ax = fig.add_axes([x0, 0.215, 0.261, 0.548])
        ax.set(xlim=(left, right), ylim=(-0.48, 4.55), yticks=[])
        ax.set_title(title, loc="left", color=INK, weight="bold", size=13, pad=12)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
        ax.tick_params(axis="x", length=0, pad=8, labelsize=10, colors=SOFT)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.axhspan(3.55, 4.45, color="#E9F5F1", zorder=0)
        ax.axvline(0, color="#98ABBE", lw=1.4)
        ax.axvline(5, color=TEAL, ls=(0, (2, 3)), lw=1.3)
        for i, (key, label, color) in enumerate(ROWS):
            y = 4 - i
            if idx == 0:
                ax.text(
                    -0.08,
                    y,
                    label,
                    ha="right",
                    va="center",
                    fontsize=11,
                    weight="bold" if i == 0 else "normal",
                    transform=ax.get_yaxis_transform(),
                    color=color,
                )
            entry = cell["comparisons"][key]
            lo, hi = [entry["bootstrap"][name] for name in ("lower_pct", "upper_pct")]
            v = entry["savings_pct"]
            ax.plot([lo, hi], [y, y], lw=2.6, color=color, solid_capstyle="round")
            ax.scatter([v], [y], s=92, zorder=4, color=color, edgecolor="white", linewidth=1)
            ax.text(
                1.02,
                y,
                f"{v:+.1f}%",
                va="center",
                color=color,
                weight="bold",
                fontsize=11,
                transform=ax.get_yaxis_transform(),
            )
    fig.text(
        0.04,
        0.095,
        "Positive means faster. Lines show nominal 97.5% paired bootstrap intervals. The dotted line marks 5%.",
        color=INK,
        fontsize=11,
    )
    fig.text(
        0.04,
        0.048,
        "The highlighted row is primary. Checking half as often changes the opportunities to detect a hit.",
        color=SOFT,
        fontsize=11,
    )
    fig.savefig(dest, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).parent / "results/analysis.json"
    )
    args = parser.parse_args()
    render(args.source, args.dest)
