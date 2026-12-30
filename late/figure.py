"""Plot the measured late-start study, without its exploratory projections."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def render(source, dest):
    report = json.loads(source.read_bytes())
    cells = report["cells"]
    assert [c["task"] for c in cells] == ["noisy100", "tiny200"]
    assert report["audit"]["passed"]
    ink, muted, rule = "#132C41", "#496075", "#DDE4EA"
    teal, orange = "#007467", "#BF4B24"
    names = ["Noisy CIFAR-100", "Tiny ImageNet (32 × 32)"]
    plt.rcParams.update(
        {
            "text.color": ink,
            "axes.labelcolor": muted,
            "font.size": 11,
            "xtick.color": muted,
            "ytick.color": muted,
            "font.family": "DejaVu Sans",
        }
    )
    fig = plt.figure(figsize=(13, 7.35), facecolor="white")
    fig.text(
        0.055,
        0.928,
        "CURVATURE RESEARCH     /     MEASURED WALL TIME",
        fontsize=10,
        weight="bold",
        color=teal,
    )
    fig.text(0.055, 0.85, "Can screening beat a late start?", fontsize=27, weight="bold")
    fig.text(
        0.055,
        0.794,
        "Same stopping decisions on all 32 starts. Only Tiny ImageNet cleared the full test.",
        fontsize=14,
        color=muted,
    )
    fig.text(0.055, 0.698, "Time saved per verified hit", fontsize=15, weight="bold")
    fig.text(0.055, 0.65, "Versus the average of two late controls", color=muted)
    fig.text(0.63, 0.698, "What if we check half as often?", fontsize=15, weight="bold")
    fig.text(0.63, 0.65, "Milliseconds per hit, including failed runs", color=muted)
    a = fig.add_axes([0.055, 0.277, 0.495, 0.325])
    a.set_xlim(-10, 20)
    a.set_ylim(-0.5, 1.5)
    a.set_xticks(range(-10, 21, 5))
    a.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    a.set_yticks([])
    a.tick_params(length=0, pad=7, labelsize=10)
    for spine in a.spines.values():
        spine.set_visible(False)
    a.xaxis.grid(color=rule, zorder=0)
    a.axvline(0, color=ink, lw=1.15)
    a.axvline(5, color=teal, ls="--", lw=1.2)
    for i, cell in enumerate(cells):
        comp = cell["comparisons"]["average"]
        val = comp["savings_pct"]
        lo, hi = (comp["bootstrap"][k + "_pct"] for k in ("lower", "upper"))
        y = 1 - i
        color = teal if cell["passed"] else orange
        a.plot([lo, hi], [y, y], color=color, lw=3, zorder=2)
        a.plot([lo, hi], [y, y], "|", color=color, markersize=13)
        a.plot(val, y, "o", ms=11, color=color, mec="white", mew=1.5)
        a.text(
            -10,
            y + 0.27,
            names[i],
            fontsize=11.8,
            weight="bold",
            bbox=dict(fc="white", ec="none", pad=1.5),
        )
        a.text(
            20,
            y + 0.27,
            f"{val:.2f}%   [{lo:.2f}, {hi:.2f}]",
            ha="right",
            color=color,
            fontsize=11.4,
            weight="bold",
            bbox=dict(fc="white", ec="none", pad=1.5),
        )
    for i, cell in enumerate(cells):
        y = 0.52 - i * 0.163
        fig.text(0.63, y + 0.048, names[i], weight="bold")
        vals = [
            cell["comparisons"]["average"]["reference_ms_per_solve"],
            cell["arms"]["screen"]["ms_per_solve"],
            cell["arms"]["stride"]["ms_per_solve"],
        ]
        for j, (label, v) in enumerate(zip(["Late", "Screen", "Half as often"], vals)):
            fig.text(
                0.63 + j * 0.115, y, f"{label}  {v:.0f}", size=10.8, color=[muted, teal, ink][j]
            )
        d = cell["vs_tail"]["stride"]
        fig.text(
            0.63,
            y - 0.046,
            f"Half-frequency delayed {d['delayed']} of {d['common']} hits.",
            size=11,
            color=orange,
        )
    fig.add_artist(
        plt.Line2D([0.055, 0.945], [0.192, 0.192], color=rule, lw=1, transform=fig.transFigure)
    )
    fig.text(
        0.055,
        0.133,
        "The dashed line marks the 5% target. The 97.5% paired interval also had to exclude zero.",
        fontsize=11.4,
    )
    fig.text(
        0.055,
        0.079,
        "16 starts per task  ·  128 attempts  ·  20,000 paired resamples  ·  One small CNN on one device  ·  Calibration charged separately",
        color=muted,
        fontsize=10,
    )
    fig.savefig(dest, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument(
        "--source", type=Path, default=Path(__file__).resolve().parent / "results/analysis.json"
    )
    args = p.parse_args()
    render(args.source, args.destination)
