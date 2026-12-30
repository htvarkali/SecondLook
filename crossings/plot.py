"""Render the crossing study with draw(rows, event_report(rows)[0], destination)."""

from math import isfinite, sqrt
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter

CELLS = [(task, model) for task in ("cifar10", "cifar100") for model in ("plain", "residual")]
INK, MUTED, RULE = "#112D42", "#486178", "#CCD9E2"
BLUE, PLUM, GREEN, AMBER = "#095FA9", "#953C79", "#006C5E", "#95500B"
INTERVAL_COLOR = "#FFE3AF"
CHECKS = list(range(0, 161, 10))


def _name(cell):
    return f"CIFAR-{cell[0][5:]}  ·  {cell[1].capitalize()}"


def _wilson(d, n):
    z = 1.959963984540054
    mid = d + z * z / 2
    half = z * sqrt(d * (1 - d / n) + z * z / 4)
    return max(0.0, (mid - half) / (n + z * z)), min(1.0, (mid + half) / (n + z * z))


def _prepare(rows, events):
    group = {cell: [] for cell in CELLS}
    by_seed = {event["seed"]: event for event in events}
    if len(by_seed) != len(events) or not rows:
        raise ValueError("Expected a nonempty study and unique event seeds")
    pairs = []
    for row in rows:
        seed = row["seed"]
        cell = row["task"], row["model"]
        event = by_seed.pop(seed, None)
        if event is None or cell not in group or cell != (event["task"], event["model"]):
            raise ValueError(f"Missing, duplicate or mismatched observation for {seed}")
        if event["confirmed"] and not event["candidate"]:
            raise ValueError("Confirmation requires a candidate")
        for field in ("a_hits", "b_hits", "train_ce"):
            trace = row[field]
            if len(trace) != len(CHECKS) or not all(isfinite(x) and x >= 0 for x in trace):
                raise ValueError(f"Invalid {field} for {seed}")
            if field != "train_ce" and max(trace) > 1000:
                raise ValueError("Invalid number of correct predictions")
        if event["candidate"]:
            j, k = event["j"], event["k"]
            a, b = row["a_hits"], row["b_hits"]
            if (
                j not in range(1, 16)
                or k != (a[j] + a[j + 1] + 1) // 2
                or a[j] - a[j + 1] < 10
                or max(a[:j]) >= k
                or event["confirmed"] != (b[j] >= k > b[j + 1] and b[j] - b[j + 1] >= 10)
            ):
                raise ValueError(f"Selected event disagrees with measurements for {seed}")
        group[cell].append(event)
        pairs.append((event, row))
    if by_seed or any(len(g) > 16 for g in group.values()):
        raise ValueError("Unexpected events or more than 16 starts in a cell")
    example = min(pairs, key=lambda p: (not p[0]["confirmed"], not p[0]["candidate"], p[0]["seed"]))
    return group, example


def _number(x, y):
    """Show enough digits to preserve a small decrease in mean cross entropy."""
    for precision in range(3, 9):
        left, right = f"{x:.{precision}f}", f"{y:.{precision}f}"
        if left != right:
            break
    return f"{left}  →  {right}"


def draw(rows, events, destination):
    """Save a figure from corresponding per-start records and event dictionaries.

    The figure uses all supplied starts in each cell. Missing starts block a pass.
    Rows with split_sha256="synthetic" visibly mark the figure as a preview.
    """
    rows, events = list(rows), list(events)
    group, (event, example) = _prepare(rows, events)
    synthetic = any(row.get("split_sha256") == "synthetic" for row in rows)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "figure.facecolor": "white",
            "axes.facecolor": "none",
        }
    ):
        fig = plt.figure(figsize=(13.2, 10.8))
        try:
            _render(fig, group, event, example, synthetic)
            fig.savefig(destination, dpi=180, facecolor="white")
        finally:
            plt.close(fig)


def _render(fig, group, event, row, synthetic):
    left, right = 0.048, 0.952

    def label(x, y, value, size=10, color=INK, align="left", bold=False):
        fig.text(
            x,
            y,
            value,
            va="center",
            ha=align,
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
        )

    def rule(y):
        fig.add_artist(Line2D([left, right], [y, y], color=RULE, lw=0.85))

    def band(x, y, w, h, color):
        fig.add_artist(Rectangle((x, y), w, h, lw=0, color=color, zorder=-1))

    n = sum(map(len, group.values()))
    label(left, 0.961, "CIFAR     /     VALIDATION DURING TRAINING", 10.7, GREEN, bold=True)
    label(
        right,
        0.961,
        "SYNTHETIC DATA    •    PREVIEW ONLY"
        if synthetic
        else f"{n} / 64 STARTS     •     17 CHECKS PER START",
        10.5,
        AMBER if synthetic else MUTED,
        "right",
        True,
    )
    label(left, 0.909, "Can validation accuracy fall as training loss declines?", 21, bold=True)
    label(
        left,
        0.865,
        "Panel A selects its largest drop after a first hit while training loss falls by more than 10⁻⁶. "
        "Earlier pairs win ties.",
        11.3,
    )
    label(
        left,
        0.838,
        "Panel B must cross below the same threshold at the same step. "
        "Both panels must lose at least 10 correct answers out of 1,000.",
        11.3,
    )
    rule(0.81)

    stats = [
        (cell, len(g), sum(e["candidate"] for e in g), sum(e["confirmed"] for e in g))
        for cell, g in group.items()
    ]
    passed = sum(total == 16 and d >= 4 for _, total, _, d in stats)
    verdict = (
        "Incomplete study" if n != 64 else ("Criterion met" if passed >= 3 else "Criterion not met")
    )
    label(left, 0.776, "01    Confirmed reversals", 14.5, bold=True)
    label(
        right,
        0.776,
        f"{verdict}    ·    {passed} of 4 cells reached 4 confirmations in 16 starts",
        10.7,
        GREEN if n == 64 and passed >= 3 else AMBER,
        "right",
        True,
    )

    centers = [0.693, 0.65, 0.607, 0.564]
    for i in (0, 2):
        band(left, centers[i] - 0.0215, right - left, 0.043, "#F3F7FA")
    for x, header, align in [
        (left + 0.007, "Dataset and network", "left"),
        (0.287, "A candidates", "center"),
        (0.410, "B confirmed", "center"),
        (right - 0.008, "Confirmed   [95% Wilson]", "right"),
    ]:
        label(x, 0.735, header, 9.9, MUTED, align, True)
    forest = fig.add_axes((0.49, centers[-1] - 0.0215, 0.274, 4 * 0.043))
    forest.set(xlim=(-0.035, 1.035), ylim=(3.5, -0.5), yticks=[])
    forest.spines[:].set_visible(False)
    forest.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    forest.tick_params(
        axis="x",
        top=True,
        labeltop=True,
        bottom=False,
        labelbottom=False,
        length=0,
        pad=8,
        labelsize=9.5,
    )
    for tick in (0, 0.25, 0.5, 0.75, 1):
        forest.axvline(
            tick,
            color=AMBER if tick == 0.25 else RULE,
            lw=1,
            linestyle="--" if tick == 0.25 else "-",
            zorder=0,
        )
    for i, (cell, total, c, d) in enumerate(stats):
        y = centers[i]
        label(left + 0.007, y, _name(cell), 11, bold=True)
        label(0.287, y, f"{c} / {total}" if total else "—", 11, align="center")
        label(0.410, y, f"{d} / {total}" if total else "—", 11.5, GREEN, "center", True)
        if total:
            lo, hi = _wilson(d, total)
            forest.plot([lo, hi], [i, i], lw=2, color=GREEN, solid_capstyle="round")
            forest.plot(d / total, i, "o", ms=8, color=GREEN, mec="white", mew=1)
            text = f"{d / total:.1%}   [{lo:.1%}, {hi:.1%}]"
        else:
            text = "—"
        label(right - 0.008, y, text, 10.2, align="right")
    label(
        left,
        0.513,
        "The prespecified criterion requires at least 25% confirmed starts in at least three cells. "
        "Every start counts, including those without a candidate.",
        9.9,
        MUTED,
    )
    rule(0.488)

    j, k = event["j"], event["k"]
    status = (
        "Confirmed"
        if event["confirmed"]
        else "Candidate only"
        if event["candidate"]
        else "No candidate"
    )
    label(left, 0.452, "02    One training trajectory", 14.5, bold=True)
    label(
        right,
        0.452,
        f"{_name((row['task'], row['model']))}    ·    Seed {row['seed']}    ·    {status}",
        11,
        GREEN if event["confirmed"] else MUTED,
        "right",
        True,
    )
    acc = fig.add_axes((0.108, 0.251, 0.563, 0.159))
    loss = fig.add_axes((0.108, 0.120, 0.563, 0.102))
    a, b = [[v / 10 for v in row[name]] for name in ("a_hits", "b_hits")]
    ce = row["train_ce"]
    traces = [(acc, a, BLUE, "o", "-"), (acc, b, PLUM, "s", "--"), (loss, ce, GREEN, "^", "-")]
    for axis, values, color, marker, line in traces:
        axis.plot(
            CHECKS,
            values,
            color=color,
            marker=marker,
            ms=4.3,
            lw=1.85,
            mec="white",
            mew=0.5,
            ls=line,
            zorder=2,
        )
        if j is not None:
            axis.plot(
                CHECKS[j : j + 2],
                values[j : j + 2],
                color=color,
                lw=2.8,
                marker=marker,
                ms=7,
                ls=line,
                mec="white",
                mew=0.8,
                zorder=3,
            )
    if j is not None:
        acc.axhline(k / 10, color=AMBER, ls=(0, (4, 3)), lw=1.3, zorder=1)
    for axis in (acc, loss):
        if j is not None:
            axis.axvspan(CHECKS[j], CHECKS[j + 1], color=INTERVAL_COLOR, lw=0, zorder=-1)
        axis.set_xlim(-2, 162)
        axis.set_xticks(range(0, 161, 20))
        axis.tick_params(length=0, labelsize=9.4, pad=5)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=4 if axis is acc else 3))
        axis.set_axisbelow(True)
        axis.grid(axis="y", color=RULE, lw=0.65)
        axis.spines[:].set_visible(False)
        axis.margins(y=0.13)
    acc.tick_params(labelbottom=False)
    acc.set_ylabel("Accuracy", labelpad=6)
    acc.yaxis.set_major_formatter(PercentFormatter(100))
    loss.set_ylabel("Train CE", labelpad=6)
    loss.set_xlabel("Optimizer updates", labelpad=4)
    band(0.707, 0.12, 0.245, 0.29, "#F3F7FA")
    x = 0.723
    if j is None:
        label(x, 0.383, "No qualifying pair", 11, INK, bold=True)
        label(x, 0.354, "Showing all recorded checks", 9.6, MUTED)
    else:
        label(x, 0.383, f"Updates {10 * j} → {10 * (j + 1)}", 11.6, INK, bold=True)
        label(x, 0.351, f"Threshold k = {k} / 1,000  ({k / 10:.1f}%)", 10, AMBER, bold=True)
    for i, (_, values, color, marker, style) in enumerate(traces):
        y = 0.309 - 0.071 * i
        fig.add_artist(
            Line2D(
                [x, x + 0.033],
                [y, y],
                color=color,
                ls=style,
                lw=2,
                marker=marker,
                ms=5,
                markevery=[0],
            )
        )
        label(
            x + 0.045,
            y,
            ["Panel A accuracy", "Panel B accuracy", "Training cross entropy"][i],
            10.2,
            color,
            bold=True,
        )
        if j is not None:
            detail = (
                f"{values[j]:.1f}%  →  {values[j + 1]:.1f}%"
                if i < 2
                else _number(values[j], values[j + 1])
            )
            label(x + 0.045, y - 0.028, detail, 11.1)
    rule(0.061)
    selection = (
        "confirmed starts"
        if event["confirmed"]
        else "candidates"
        if j is not None
        else "all starts"
    )
    label(
        left,
        0.041,
        f"Example uses the smallest seed among {selection}. "
        "Only recorded checks are shown. Intervals describe variation across starts on fixed panels.",
        9.5,
        MUTED,
    )
    label(
        left,
        0.019,
        "Source · CIFAR training splits only. Each task uses 3,200 training images and two disjoint "
        "1,000-image panels. Training CE is mean cross entropy.",
        9.5,
        MUTED,
    )
