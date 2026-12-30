"""Plot the locked analysis. Run python compare.py [--input FILE] [--output PNG]."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
from matplotlib.transforms import blended_transform_factory

HERE = Path(__file__).resolve().parent
TRIAL = HERE if (HERE / "analyze.py").exists() else HERE.parent
DEFAULT = (TRIAL if (TRIAL / "analyze.py").exists() else TRIAL / "trial") / "results"
REFS = {"average": "Dense mean", "one": "One look", "tail": "Late start", "period": "Periodic"}
INK, DIM, TEAL, LIGHT = "#172E43", "#516578", "#006D68", "#DFE7EC"


def draw(data, output):
    """Show paired cost differences and both directions of stopping discrepancies."""
    cells = data["cells"]
    if len(cells) != 4 or any(len(c["seeds"]) != 16 for c in cells):
        raise ValueError("Expected four cells with 16 paired starts each")
    fig, ax = plt.subplots(figsize=(10, 6.8))
    fig.subplots_adjust(left=0.308, right=0.652, top=0.82, bottom=0.207)
    tx = blended_transform_factory(fig.transFigure, ax.transData)

    def label(x, y, text, align="left", color=INK, bold=False, size=9):
        ax.text(
            x,
            y,
            text,
            transform=tx,
            va="center",
            ha=align,
            color=color,
            fontsize=size,
            weight="bold" if bold else "normal",
            clip_on=False,
        )

    def note(y, text, size=8.2, color=DIM):
        fig.text(0.026, y, text, fontsize=size, color=color)

    fig.text(
        0.026, 0.943, "Wall time saved per verified success", fontsize=16, weight="bold", color=INK
    )
    note(
        0.904,
        f"Three-look screening (multi) versus each reference   ·   "
        f"{len(cells[0]['seeds'])} paired starts per setting   ·   All failed attempts included",
        10,
    )
    for x, text, align in [
        (0.026, "Setting", "left"),
        (0.183, "Reference", "left"),
        (0.48, "Savings (%)   ·   Positive favors multi", "center"),
        (0.731, "Saved", "right"),
        (0.819, "Invalid", "right"),
        (0.877, "Lost", "center"),
        (0.958, "Later", "center"),
    ]:
        label(x, -1.24, text, align, bold=True, size=8.5)
    ax.set_ylim(17.35, -0.55)
    bounds, undefined, differences = [0], 0, []
    arrows = []
    for idx, cell in enumerate(cells):
        y0 = 4.6 * idx
        name = f"CIFAR-{cell['task'][5:]}"
        label(0.026, y0 + 1, name, bold=True, size=10)
        label(0.026, y0 + 2, cell["model"].capitalize(), color=DIM)
        ax.plot([0.026, 0.984], [y0 - 0.73] * 2, transform=tx, clip_on=False, lw=0.7, color=LIGHT)
        comparisons = cell["comparisons"]
        for j, (ref, title) in enumerate(REFS.items()):
            y, primary = y0 + j, ref == "average"
            color = TEAL if primary else DIM
            item = comparisons[ref]
            pct, boot = item["savings_pct"], item["bootstrap"]
            low, high = boot["lower_pct"], boot["upper_pct"]
            bounds.extend(x for x in (low, high, pct) if x is not None)
            label(0.183, y, title, color=color, bold=primary)
            label(
                0.731,
                y,
                "—" if pct is None else f"{pct:.1f}%".replace("-", "−"),
                "right",
                color,
                primary,
            )
            label(0.819, y, f"{boot['invalid']:,}", "right", DIM)
            undefined += (low is None) + (high is None)
            if high is None:
                ax.text(
                    0.98,
                    y,
                    "Both bounds −∞",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    color=DIM,
                    fontsize=8,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3},
                )
            elif low is None:
                arrows.append((y, high, color))
            else:
                ax.plot([low, high], [y, y], "|-", color=color, lw=1.25, ms=5)
            if pct is not None:
                ax.plot(
                    pct,
                    y,
                    "D" if primary else "o",
                    color=color,
                    ms=5,
                    zorder=4,
                    markerfacecolor=color if primary else "white",
                    markeredgewidth=1.3,
                )
            pair = comparisons["dense" if primary else ref]["paired"]
            for x, first, second in [(0.877, "lost", "gained"), (0.958, "delayed", "earlier")]:
                label(x, y, f"{pair[first]} / {pair[second]}", "center")
            if primary:
                t = comparisons["twin"]["paired"]
                if any(t[k] != pair[k] for k in ("lost", "gained", "delayed", "earlier")):
                    differences.append(
                        f"{name} {cell['model']}  {t['lost']}/{t['gained']}, "
                        f"{t['delayed']}/{t['earlier']}"
                    )
    margin = max(1, 0.08 * (max(bounds) - min(bounds)))
    left = min(bounds) - margin
    ax.set_xlim(left, max(bounds) + margin)
    for y, high, color in arrows:
        ax.plot([left, high], [y, y], "--", color=color, lw=1.1)
        ax.plot(left, y, "<", color=color, ms=5, clip_on=False)
        ax.plot(high, y, "|", color=color, ms=5)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.xaxis.set_major_formatter(
        PercentFormatter(xmax=100, decimals=0 if max(bounds) - min(bounds) >= 5 else 1)
    )
    ax.tick_params(axis="x", colors=DIM, labelsize=8.5, length=0)
    if len(bounds) == 1:
        ax.set_xticks([])
    else:
        ax.axvline(0, lw=1, color="#778C9A", zorder=1)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=LIGHT, lw=0.5)
    note(
        0.137,
        f"Whiskers show descriptive {100 * data['coverage']:g}% paired bootstrap intervals. "
        f"Invalid draws have zero successes for either method ({data['draws']:,} draws per row).",
    )
    note(
        0.112,
        f"Invalid draws count as −∞. Bounds at −∞ total {undefined} of 32. "
        "Left arrows extend to −∞. A dash marks undefined savings.",
    )
    note(
        0.087,
        "Lost and Later show multi / reference counts. Lost counts successes missed by one "
        "method. Later compares starts where both succeeded.",
    )
    note(
        0.062,
        "Dense mean averages two full-validation controls. Stop counts use the first control. "
        "Late start and Periodic skip scheduled checks.",
    )
    for i in range(0, len(differences), 2):
        note(
            0.037 - 0.022 * (i // 2),
            "Second control differences (Lost, Later)    "
            + "    ·    ".join(differences[i : i + 2]),
            7.7,
        )
    fig.savefig(output, dpi=220, facecolor="white", format="png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT / "analysis.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.input.read_text()), args.output or args.input.with_name("compare.png"))
