"""Visualize two cases from the prespecified secondary threshold scan."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from event_report import event_report
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
from report import HERE, read_records


def examples(rows):
    events, _ = event_report(rows)
    by_seed = {r["seed"]: r for r in rows}
    # These two illustrative filters were chosen after the analysis.
    strict = [e for e in events if e["scan_a_changes"] >= 7 and e["ce_strict"]]
    both = [e for e in events if e["scan_replicated"]]
    if not strict or not both:
        raise ValueError("Example selection applies only to the original trajectories")
    return [(by_seed[e["seed"]], e) for e in (strict[0], both[0])]


def draw(path):
    rows, _, _ = read_records(HERE / "results")
    examples_to_plot = examples(rows)
    if [r["seed"] for r, _ in examples_to_plot] != [86012, 85009]:
        raise ValueError("The two illustrative records changed")
    ink = "#132e44"
    mid = "#425d71"
    blue = "#255ec5"
    teal = "#007967"
    orange = "#a35709"
    steps = list(range(0, 161, 10))
    fig = plt.figure(figsize=(13.2, 8.8), facecolor="white")

    def label(x, y, s, size=11, color=ink, bold=False):
        fig.text(
            x,
            y,
            s,
            color=color,
            fontsize=size,
            fontweight="bold" if bold else "normal",
            va="center",
        )

    label(0.058, 0.946, "CIFAR    /    SECONDARY THRESHOLD SCAN", 10, teal, True)
    label(0.058, 0.885, "Accuracy crossed the same threshold repeatedly", 23, ink, True)
    label(
        0.058,
        0.832,
        "For each run, panel A selected the smallest threshold with the most changes. Panel B used that same threshold.",
        11.6,
        mid,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=blue, marker="o", label="Panel A"),
            Line2D([], [], color=teal, marker="s", ls="--", label="Panel B"),
            Line2D([], [], color=orange, ls=":", lw=2, label="Selected threshold"),
        ],
        bbox_to_anchor=(0.049, 0.8),
        loc="upper left",
        ncol=3,
        frameon=False,
        fontsize=10.5,
        labelcolor=ink,
        handlelength=2.8,
        columnspacing=2,
    )
    for i, (row, event) in enumerate(examples_to_plot):
        left = 0.074 + 0.474 * i
        a, b = event["scan_a_changes"], event["scan_b_changes"]
        threshold = event["scan_k"] / 10
        name = f"CIFAR-{row['task'][5:]}  ·  {row['model'].capitalize()} CNN  ·  Seed {row['seed']}"
        label(left, 0.708, name, 13.1, ink, True)
        label(
            left, 0.67, f"Threshold {threshold:g}%     /     {a} changes on A, {b} on B", 10.8, mid
        )
        top = fig.add_axes([left, 0.417, 0.396, 0.216])
        bottom = fig.add_axes([left, 0.183, 0.396, 0.139])
        for panel, ax in enumerate((top, bottom)):
            ax.set_xlim(-3, 163)
            ax.set_xticks(list(range(0, 161, 20)))
            ax.spines[:].set_visible(False)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(axis="both", colors=mid, labelsize=9.5, length=0, pad=6)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dce6ec", linewidth=0.9)
            ax.tick_params(labelbottom=panel == 1)
            if panel:
                ax.set_xlabel("Optimizer updates", color=mid, labelpad=7)
        top.axhline(threshold, linestyle=":", color=orange, lw=2)
        for field, color, style, marker in [
            ("a_hits", blue, "-", "o"),
            ("b_hits", teal, "--", "s"),
        ]:
            top.plot(
                steps,
                [n / 10 for n in row[field]],
                lw=1.95,
                linestyle=style,
                marker=marker,
                color=color,
                mec="white",
                mew=0.8,
                ms=5.5,
            )
        top.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}%"))
        top.set_ylim(0, 10 if i == 0 else 40)
        ce = row["train_ce"]
        decreases = sum(x > y for x, y in zip(ce, ce[1:]))
        label(
            left,
            0.362,
            f"Training cross entropy fell in {decreases} of 16 intervals",
            10.8,
            teal if decreases == 16 else ink,
            True,
        )
        bottom.plot(steps, ce, lw=1.9, color=ink, marker="o", ms=4.5, mec="white", mew=0.7)
        bottom.margins(y=0.12)
    label(
        0.058,
        0.067,
        "Illustrative runs selected after analysis. Counts include changes in both directions. Crossing times can differ between panels.",
        10,
        mid,
    )
    label(
        0.058,
        0.036,
        "Each panel contains 1,000 images. Training loss uses all 3,200 training images at each check. Only recorded checks are shown.",
        10,
        mid,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    draw(p.parse_args().out)
