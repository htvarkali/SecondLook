"""Draw paired primary and descriptive speed comparisons from the released receipt summary."""

from pathlib import Path
import argparse
import json
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator


def draw(source, out):
    data = json.loads(source.read_bytes())
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4))
    navy = "#132E47"
    gray = "#526B81"
    red = "#A0402E"
    teal = "#007969"
    fig.subplots_adjust(top=0.77, bottom=0.21, left=0.177, right=0.952, wspace=0.18)
    labels = [
        "Joint vs full",
        "Adaptive vs full",
        "Fixed vs full",
        "Adaptive vs fixed",
        "Joint vs adaptive",
    ]
    for i, (task, label) in enumerate(
        [("noisy100", "Noisy CIFAR-100"), ("tiny200", "Tiny ImageNet · 32 × 32")]
    ):
        ax = axes[i]
        cell = next(x for x in data["cells"] if x["model"] == "plain" and x["task"] == task)
        ax.set_title(label, loc="left", pad=15, color=navy, fontweight="bold", fontsize=14)
        ax.axvspan(0, 5, color="#F1F5F7", zorder=0)
        ax.axvline(0, lw=1, color=gray)
        ax.axvline(5, ls="--", color=gray, lw=1)
        ax.set_ylim(4.6, -0.7)
        ax.set_yticks(range(len(labels)), labels if i == 0 else [""] * len(labels))
        for j, l in enumerate(labels):
            info = cell["comparisons"][l.lower()]
            v = info["savings_pct"]
            b = info["bootstrap"]
            lo, hi = b["lower_pct"], b["upper_pct"]
            color = teal if j == 0 else gray
            if v is None:
                ax.text(
                    0.5,
                    j,
                    "No hit ratio",
                    transform=ax.get_yaxis_transform(),
                    ha="center",
                    color=red,
                )
                continue
            desc = f"{v:+.1f}%"
            if lo is not None and hi is not None:
                ax.plot(
                    [lo, hi], [j, j], lw=2.5 if j == 0 else 1.7, color=color, solid_capstyle="round"
                )
            else:
                desc += "  (unbounded)"
            ax.scatter(
                [v],
                [j],
                color=color,
                s=52 if j == 0 else 34,
                edgecolors="white",
                linewidth=0.7,
                zorder=4,
            )
            ax.annotate(
                desc,
                xy=(v, j),
                xytext=(0, 9),
                textcoords="offset points",
                ha="center",
                color=color,
                fontsize=10,
                weight="bold" if j == 0 else "normal",
            )
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#D9E3E8", alpha=0.55, linewidth=0.65)
        ax.tick_params(length=0, pad=7, labelcolor=navy, labelsize=11)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.margins(x=0.15)
        ax.set_xlabel("Wall time saved per verified hit", color=navy, labelpad=10, fontsize=11)
    fig.text(
        0.04,
        0.928,
        "Do fewer validation images translate to faster training?",
        color=navy,
        weight="bold",
        fontsize=19,
    )
    fig.text(
        0.04,
        0.865,
        "Plain CNN   /   24 paired starts per task   /   Positive values favor the first policy   /   Shaded region spans 0–5%",
        color=gray,
        fontsize=11,
    )
    fig.text(
        0.04,
        0.066,
        "Lines show nominal 97.5% paired bootstrap intervals. Failed runs count toward time. Only joint vs full is primary.",
        color=gray,
        fontsize=10.5,
    )
    fig.savefig(out, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    draw(Path(__file__).parent / "results/analysis.json", a.out)
