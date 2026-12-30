"""Rebuild the paper's vector figures from the held-out policy summaries."""
import csv
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
SPEC = json.loads((ROOT / "configs/study.json").read_text())
SETTINGS = [name for name, _, _ in SPEC["settings"]]
NETWORKS = [name.split("_")[1].replace("-", "–") for name in SETTINGS]
TASKS = ["XOR" if name.startswith("xor_") else "Parity" for name in SETTINGS]
METHODS = ("Matched", "History", "Weights", "Curvature", "Width", "Tangent")
INK, GRID = "#17283d", "#d7dfe7"
SERIES = {"Timeout": ("o", "#086187"), "Matched": ("s", "#b54613")}
STYLE = {"font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK,
         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
         "axes.spines.left": False, "axes.spines.bottom": False}


def primary_rows(path, key, names):
    """Fail on missing or duplicated primary cells. Never pool across splits."""
    rows = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "1" or row[key] not in names:
                continue
            cell = row["setting"], row[key]
            if cell in rows:
                raise ValueError(f"{path}: duplicate primary row {cell}")
            rows[cell] = row
    required = {(s, name) for s in SETTINGS for name in names}
    if set(rows) != required:
        raise ValueError(f"{path}: unexpected or missing cells {set(rows) ^ required}")
    return rows


def number(value):
    if value == "":
        return np.nan
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"Unexpected nonfinite value {value}")
    return result


def forest(rows):
    fig = Figure(figsize=(6.65, 3.10))
    ax = fig.add_axes([.18, .16, .49, .725])
    ax.set_yticks(range(len(SETTINGS)), [f"{t}  {n}" for t, n in zip(TASKS, NETWORKS)])
    ax.set_ylim(len(SETTINGS) - .5, -.5)
    ax.tick_params(length=0, pad=5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.set_xlabel("Change in cost per solution (%)", labelpad=4)
    ax.grid(axis="x", lw=.5, color=GRID, zorder=0)
    ax.axvline(0, color=INK, lw=.95)
    ax.text(1.06, 1.04, "Change [99.5% interval]", transform=ax.transAxes, weight="bold")
    legend = []
    for ref, offset in zip(SERIES, (-.185, .185)):
        marker, color = SERIES[ref]
        legend.append(Line2D([], [], marker=marker, color=color, ms=4.5, label=f"vs {ref}"))
        for i, setting in enumerate(SETTINGS):
            row = rows[setting, ref]
            estimate, lo, hi = (number(row[k]) for k in ("pct", "low", "high"))
            n, valid = int(row["n_boot"]), int(row["valid_boot"])
            if n != SPEC["bootstrap"] or not 0 <= valid <= n:
                raise ValueError(f"Unexpected number of replicates for {setting}, {ref}")
            interval = np.isfinite(estimate) and valid == n
            if np.isfinite(lo) != interval or np.isfinite(hi) != interval or lo > hi:
                raise ValueError(f"Inconsistent interval for {setting}, {ref}")
            y = i + offset
            if interval:
                # A percentile interval need not contain the point estimate.
                ax.plot([lo, hi], [y, y], color=color, lw=1.35, marker="|", ms=5)
            if np.isfinite(estimate):
                ax.plot(estimate, y, marker, color=color, ms=4.5, zorder=3)
            value = f"{estimate:+6.2f}" if np.isfinite(estimate) else "     —"
            bounds = f"[{lo:+6.2f}, {hi:+6.2f}]" if interval else "       —"
            ax.text(1.055, y, f"{value} {bounds}".replace("-", "−"), va="center",
                    transform=ax.get_yaxis_transform(), family="DejaVu Sans Mono",
                    fontsize=8, color=color)
    for y in np.arange(.5, len(SETTINGS), 1):
        ax.plot([-.35, 1.65], [y, y], transform=ax.get_yaxis_transform(),
                clip_on=False, color=GRID, lw=.55)
    ax.margins(x=.075)
    ax.legend(handles=legend, ncol=2, frameon=False, loc="lower left",
              bbox_to_anchor=(0, 1.022), borderaxespad=0, borderpad=0,
              columnspacing=1.5, handlelength=1.35, handletextpad=.55)
    return fig


def diagnostics(rows):
    fig = Figure(figsize=(6.65, 2.92))
    panels = [
        ("auc", "A   Failure ROC AUC", (.5, 1), ("#f4f7fa", "#195881"), ".3f"),
        ("vs_timeout_pct", "B   Cost vs Timeout (%)", (-25, 25),
         ("#086187", "#f8f9fb", "#ae411a"), "+.1f"),
    ]
    for i, (field, title, limits, colors, fmt) in enumerate(panels):
        left = .136 + i * .445
        ax = fig.add_axes([left, .20, .41, .60])
        data = np.array([[number(rows[s, m][field]) for s in SETTINGS] for m in METHODS])
        if field == "auc" and np.any((data < 0) | (data > 1)):
            raise ValueError("AUC must be in [0, 1]")
        cmap = LinearSegmentedColormap.from_list(field, colors)
        norm = Normalize(*limits, clip=True)
        im = ax.pcolormesh(range(len(SETTINGS)), range(len(METHODS)), data, cmap=cmap,
                          norm=norm, shading="nearest", edgecolors="white", linewidth=1)
        ax.invert_yaxis()
        ax.set_xticks(range(len(SETTINGS)), [f"{t}\n{n}" for t, n in zip(TASKS, NETWORKS)])
        ax.set_yticks(range(len(METHODS)), METHODS)
        ax.tick_params(length=0, labelleft=not i, labeltop=True, labelbottom=False, pad=4)
        ax.set_title(title, fontsize=9.5, fontweight="bold", loc="left", pad=6)
        for (y, x), value in np.ndenumerate(data):
            label = format(value, fmt).replace("-", "−") if np.isfinite(value) else "—"
            if field == "vs_timeout_pct" and value == 0:
                label = "0.0"
            rgb = np.array(cmap(norm(value))[:3])
            brightness = ((rgb + .055) / 1.055) ** 2.4 @ [.2126, .7152, .0722]
            color = "white" if np.isfinite(value) and brightness < .22 else INK
            ax.text(x, y, label, ha="center", va="center", color=color, fontsize=8)
        cax = fig.add_axes([left + .035, .102, .34, .029])
        bar = fig.colorbar(im, cax=cax, orientation="horizontal",
                           extend="both" if i else "min",
                           ticks=[-25, 0, 25] if i else [.5, .75, 1])
        bar.outline.set_visible(False)
        bar.solids.set_rasterized(False)
        bar.solids.set_edgecolor("face")  # Avoid hairline gaps in vector viewers.
        cax.tick_params(length=0, labelsize=7.5, pad=2)
    return fig


def render(source=ROOT / "results/study", destination=ROOT / "paper/figures"):
    contrasts = primary_rows(source / "contrasts.csv", "reference", SERIES)
    summary = primary_rows(source / "summary.csv", "method", METHODS)
    with mpl.rc_context(STYLE):
        figures = {"contrasts": forest(contrasts), "diagnostics": diagnostics(summary)}
        destination.mkdir(exist_ok=True, parents=True)
        for name, fig in figures.items():
            fig.savefig(destination / f"{name}.pdf", metadata={"CreationDate": None})


if __name__ == "__main__":
    render()
