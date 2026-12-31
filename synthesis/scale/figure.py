"""Plot paired training time saved by Move, including ranking and setup."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
INK, TEAL, RUST, GRID = "#19334B", "#007C78", "#B24925", "#DDE3E9"
HOSTS = (("local", "Apple M1", TEAL, "o", 0.17),
         ("ci", "AMD EPYC 7763", RUST, "s", -0.17))
MODELS = (("average", "A   Pooled"), ("segments", "B   Two segments"))
ROWS = (("full", "Full", 5.4), ("uniform", "Uniform", 4.4), ("fixed", "Fixed", 3.4),
        ("late", "Late", 2), ("schedule", "Schedule", 1), ("late_move", "Late Move", 0))


def plot():
    results = {host: json.loads((HERE/"results"/host/"complete.json").read_bytes())["tasks"]
               for host, *_ in HOSTS}
    mpl.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 3.17), sharex=True, sharey=True)
    fig.subplots_adjust(left=.157, right=.985, bottom=.165, top=.81, wspace=.115)
    for ax, (task, title) in zip(axes, MODELS):
        ax.set_title(title, weight="bold", loc="left", size=8.8, pad=6)
        ax.set(xlim=(-20.5, 26), ylim=(-.48, 5.88))
        ax.set_xticks([-20, -10, 0, 10, 20])
        ax.set_yticks([y for _, _, y in ROWS], [name for _, name, _ in ROWS])
        ax.tick_params(length=0, pad=5)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=.55)
        ax.axvline(0, color=INK, lw=.8)
        ax.axhline(2.7, color=GRID, lw=.7)
        for host, _, color, marker, offset in HOSTS:
            data = results[host][task]["primary_vs"]
            for key, _, y in ROWS:
                low, high = data[key]["ci9875"]
                point = data[key]["percent"]
                if not ax.get_xlim()[0] < low <= point <= high < ax.get_xlim()[1]:
                    raise ValueError(f"Check interval and plot limits for {host}/{task}/{key}")
                ax.errorbar(point, y+offset, xerr=[[point-low], [high-point]],
                            color=color, fmt=marker, lw=1, ms=3.5, capsize=1.7, zorder=4)
    handles = [Line2D([], [], marker=marker, color=color, lw=1, ms=3.8, label=label)
               for _, label, color, marker, _ in HOSTS]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False,
               handlelength=1.7, columnspacing=2.4)
    fig.text(.01, .836, "Move vs.", weight="bold")
    fig.text(.56, .028, "Training time saved per verified hit (%)", ha="center")
    out = HERE.parent/"figures"
    fig.savefig(out/"scale.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out/"scale.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    plot()
