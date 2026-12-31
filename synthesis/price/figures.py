"""Build the manuscript plots directly from the formulas and archived study summaries."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr, ndtri

from price import U, U_d

SYNTHESIS = Path(__file__).resolve().parents[1]
OUT = SYNTHESIS / "figures"
NAVY, GREEN, ORANGE, GRAY = "#142F46", "#00756D", "#AC4822", "#567082"
plt.rcParams.update({
    "font.size": 8, "axes.labelcolor": NAVY, "text.color": NAVY, "axes.titleweight": "bold",
    "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#BAC8CC", "axes.linewidth": .6, "xtick.color": GRAY,
    "ytick.color": GRAY, "xtick.major.size": 0, "ytick.major.size": 0,
    "pdf.fonttype": 42, "lines.linewidth": 1.65, "axes.axisbelow": True,
})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for extension, fields in [("png", ["Software"]), ("pdf", ["Creator", "Producer", "CreationDate"])]:
        fig.savefig(OUT / f"{name}.{extension}", dpi=240, bbox_inches="tight", pad_inches=.05,
                    metadata=dict.fromkeys(fields))
    plt.close(fig)


def bounds():
    fig, (left, right) = plt.subplots(1, 2, figsize=(5.25, 2.12))
    fig.subplots_adjust(wspace=.4)
    for ax in (left, right):
        ax.grid(axis="y", color="#E1E8EB", lw=.6)
    d = np.arange(1, 65)
    x = np.linspace(.0001, .9999, 10000)
    distance = np.linspace(.005, 6, 180)
    for alpha, color, style in [(.01, NAVY, "-"), (.05, GREEN, "--")]:
        height = [1] + [U_d(alpha, 1., i) for i in d[1:]]
        left.plot(d, height, color=color, linestyle=style)
        left.axhline(U(alpha), color=color, linewidth=.8, linestyle=":")
        left.text(5, U(alpha) + .07, f"{alpha:.0%}   {U(alpha):.2f}", color=color, fontsize=7.5)
        z = ndtri(1 - alpha)
        gain = [100 * max(x * ndtr(delta * np.sqrt((1 - x) / x) - z)) for delta in distance]
        right.plot(distance, gain, color=color, linestyle=style, label=f"Risk {alpha:.0%}")
    left.set(xscale="log", xlim=(1, 64), ylim=(.85, 3.9), xlabel="Available looks", ylabel="Critical price / single price")
    left.set_xticks([1, 2, 4, 8, 16, 32, 64], labels=[1, 2, 4, 8, 16, 32, 64])
    left.minorticks_off()
    left.set_title("A   Nested observations", loc="left", pad=7)
    right.set(xlim=(0, 6), ylim=(0, 85), xlabel="Standardized shortfall", ylabel="Unseen work saved (%)")
    right.legend(loc="upper left", frameon=False, handlelength=1.7, borderpad=0, fontsize=7.3)
    right.set_title("B   Uniform panel", loc="left", pad=7)
    save(fig, "bounds")


def training():
    fig, ax = plt.subplots(figsize=(5.15, 2.6))
    rows = [("plaincheck", "history", "packed", "Plain     History vs packed"),
            ("replicate", "joint", "full", "Residual     Joint vs full"),
            ("replicate", "joint", "pair", "Residual     Joint vs pair")]
    y, labels = [], []
    ax.axvline(0, lw=.8, color=GRAY)
    ax.grid(axis="x", color="#E1E8EB", lw=.6)
    for i, (stage, arm, control, description) in enumerate(rows):
        cells = json.loads((SYNTHESIS.parent / stage / "results" / "analysis.json").read_text())["cells"]
        for j, (task, short) in enumerate([("noisy100", "CIFAR"), ("tiny200", "Tiny")]):
            pos = 6.5 - 2.75 * i - j
            cell = cells[task]
            a, b = [cell["arms"][name] for name in (arm, control)]
            assert a["solves"] == b["solves"]
            ci = cell["comparisons"][f"{arm} vs {control}"]["bootstrap"]
            wt = 100 * (1 - a["ms_per_solve"] / b["ms_per_solve"])
            im = 100 * (1 - a["images"] / b["images"])
            ax.plot([ci["lower_pct"], ci["upper_pct"]], [pos, pos], color=GREEN, lw=1.4)
            ax.scatter(wt, pos, marker="o", s=21, color=GREEN, label="Time per hit" if not y else None, zorder=3)
            ax.scatter(im, pos, marker="D", s=17, color=ORANGE, facecolors="none",
                       label="Images scored" if not y else None, zorder=2)
            y.append(pos)
            labels.append(short)
        ax.text(-.155, y[-2]+.6, description, transform=ax.get_yaxis_transform(),
                fontsize=8, weight="bold")
    ax.set(xlim=(-6, 51), ylim=(-.6, 7.6), xlabel="Reduction relative to comparator (%)")
    ax.set_yticks(y, labels=labels)
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.54, 1.015),
              columnspacing=1.4, handletextpad=.2, borderaxespad=0)
    save(fig, "training")


def timing():
    """Display every frozen forecast, retaining the zero reference and common axes."""
    summary = json.loads((SYNTHESIS / "dial/results/summary.json").read_text())
    records = [c["arms"] for c in summary["cells"].values()]
    assert len(records) == 28
    panels = [("single", "A   One look", NAVY), ("adaptive", "B   Adaptive", GREEN)]
    values = [0.]
    for arm, _, _ in panels:
        for r in records:
            values.extend([r[arm]["predicted"], *r[arm]["measured_interval"]])
    lo, hi = 5*np.floor((min(values)-1)/5), 5*np.ceil((max(values)+1)/5)
    fig, axs = plt.subplots(1, 2, figsize=(5.25, 2.32), sharey=True, sharex=True)
    fig.subplots_adjust(wspace=.14)
    for ax, (arm, title, color) in zip(axs, panels):
        ax.plot([lo, hi], [lo, hi], color=ORANGE, lw=.95, ls="--", zorder=1)
        ax.axhline(0, color=GRAY, lw=.6, zorder=1)
        ax.axvline(0, color=GRAY, lw=.6, zorder=1)
        for r in records:
            score = r[arm]
            x, y = score["predicted"], score["measured"]
            ax.plot([x, x], score["measured_interval"], color=color, alpha=.38, lw=.8)
            ax.scatter(x, y, marker="o", s=15, edgecolors="white", linewidth=.35,
                       color=color, alpha=.92, zorder=3)
        ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Predicted saving (%)")
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, loc="left", pad=7)
    axs[0].set_ylabel("Measured saving (%)")
    save(fig, "forecast")


if __name__ == "__main__":
    bounds()
    training()
    timing()
