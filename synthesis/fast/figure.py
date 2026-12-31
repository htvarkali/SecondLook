"""Plot paid per-hit outcomes at both grids with paired campaign intervals."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
TEAL, INK, RUST, GRID = "#007C78", "#19334B", "#B24925", "#DDE3E9"
ROWS = [
    ("primary_vs", "legacy", "Legacy", 12),
    ("primary_vs", "full", "Full", 11),
    ("primary_vs", "uniform", "Uniform", 10),
    ("primary_vs", "votes", "Votes", 9),
    ("primary_vs", "union", "Union", 8),
    ("primary_vs", "bet", "Bet", 7),
    ("primary_vs", "single", "Single", 6),
    ("primary_vs", "late", "Late", 5),
    ("late_margin_vs", "late", "Late", 2),
    ("late_margin_vs", "late_uniform", "Late Uniform", 1),
    ("late_margin_vs", "late_single", "Late Single", 0),
]


def plot():
    records = json.loads((HERE/"summary.json").read_text())["tasks"]
    mpl.rcParams.update({"font.size":9,"font.family":"DejaVu Sans","axes.labelcolor":INK,
                         "text.color":INK,"xtick.color":INK,"ytick.color":INK,"pdf.fonttype":42})
    fig, axs = plt.subplots(1,2,figsize=(7.25,4.8),sharex=True,sharey=True)
    fig.subplots_adjust(left=.208,right=.975,top=.89,bottom=.155,wspace=.13)
    bounds = [v for r in records.values() for mode,key,_,_ in ROWS for v in r[mode][key]["ci975"]]
    lo,hi = min(-2,min(bounds)),max(3,max(bounds))
    pad = .055*(hi-lo)
    for ax, (task, title) in zip(axs,(("fashion","A   Fashion-MNIST"),("kmnist","B   KMNIST"))):
        data = records[task]
        ax.set(xlim=(lo-pad,hi+pad),ylim=(-.7,14))
        ax.set_title(title,loc="left",weight="bold",size=11,pad=10)
        ax.set_yticks([r[-1] for r in ROWS], [r[2] for r in ROWS])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0,pad=5)
        ax.grid(axis="x",lw=.6,color=GRID,zorder=0)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.axvline(0,color=INK,linewidth=.85)
        for y,caption in ((13.3,"Margin vs."),(3.45,"Late Margin vs.")):
            ax.axhspan(y-.55,y+.55,color="#EDF3F6",zorder=3)
            ax.text(.03,y,caption,weight="bold",va="center",transform=ax.get_yaxis_transform(),zorder=4)
        for mode,key,_,y in ROWS:
            r = data[mode][key]
            left,right = r["ci975"]
            point = r["percent"]
            color = TEAL if point>=0 else RUST
            ax.errorbar(point,y,xerr=[[point-left],[right-point]],fmt="o",ms=4.8,
                        capsize=2.6,lw=1.35,color=color,zorder=5)
    fig.text(.59,.036,"Time saved per verified hit (%)    •    Positive favors the ranked method",
             ha="center",size=9)
    out = HERE.parent/"figures"
    fig.savefig(out/"cache.png",dpi=270)
    fig.savefig(out/"cache.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    plot()
