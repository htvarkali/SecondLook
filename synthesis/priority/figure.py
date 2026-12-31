"""Plot the empirical price comparison beside the primary timing contrasts."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
TEAL, INK, RUST, GRID = "#007C78", "#19334B", "#B24925", "#DDE3E9"


def plot():
    data = json.loads((HERE/"summary.json").read_text())["tasks"]
    certificate = json.loads((HERE/"frontier.json").read_text())
    mpl.rcParams.update({"font.size":9, "text.color":INK, "xtick.color":INK,
                         "ytick.color":INK, "axes.labelcolor":INK, "pdf.fonttype":42})
    fig,(a,b) = plt.subplots(1,2,figsize=(7.3,3.25),gridspec_kw={"width_ratios":[1,1.2]})
    fig.subplots_adjust(left=.14,right=.975,top=.83,bottom=.305,wspace=.52)
    for ax in (a,b):
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=GRID,lw=.75)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_ylim(-.57,1.57)
        ax.axvline(0,color=INK,lw=.8)
    a.set_title("A   Break-even price",loc="left",fontweight="bold",fontsize=10,pad=13)
    b.set_title("B   Time saved per hit",loc="left",fontweight="bold",fontsize=10,pad=13)
    a.set_xlabel("Full panel cost (%)",labelpad=7)
    b.set_xlabel("Ranked multistage saving (%)",labelpad=7)
    a.set_yticks([1,0],["MNIST","Fashion"])
    b.set_yticks([1.16,.84,.16,-.16],["Full","Uniform","Full","Uniform"])
    b.axvline(3,color=RUST,lw=1,ls=(0,(3,3)))
    for y,task in zip((1,0),("digits","fashion")):
        cert = certificate["tasks"][task]
        scale = 100/certificate["scale"]
        uniform = cert["uniform_single"][0]*scale
        upper = cert["uniform_adaptive_upper"]*scale
        ranked = cert["priority_single"][0]*scale
        a.barh(y+.14,uniform,.19,color=INK)
        a.barh(y+.14,upper-uniform,.19,left=uniform,color="#C3D0DD")
        a.barh(y-.14,ranked,.19,color=TEAL)
        a.plot(upper,y+.14,marker="|",ms=11,color=INK)
        for dy,arm in ((.16,"full"),(-.16,"multi")):
            row = data[task]["primary_vs"][arm]
            mean = row["percent"]
            lo,hi = row["ci975"]
            forecast = 100*(1-data[task]["arms"]["priority_multi"]["forecast_ms"]/
                              data[task]["arms"][arm]["forecast_ms"])
            b.plot([lo,hi],[y+dy]*2,color=INK,lw=1.6)
            b.plot(mean,y+dy,"o",color=TEAL,ms=6)
            b.plot(forecast,y+dy,"D",color=RUST,ms=4,mfc="white",mew=1.2)
    a.set_xlim(left=0)
    b.axhline(.5,color=GRID,lw=.75)
    def marker(color,symbol,fill=None):
        return Line2D([0],[0],marker=symbol,lw=0,color=color,mfc=fill or color,ms=6)
    entries=[marker(INK,"s"),marker(TEAL,"s"),marker(TEAL,"o"),marker(RUST,"D","white")]
    fig.legend(entries,["Uniform single","Ranked single","Measured","Forecast"],
               loc="lower center",frameon=False,ncol=4,columnspacing=1.35,handletextpad=.3,fontsize=8.5)
    path = HERE.parent/"figures"/"priority"
    fig.savefig(path.with_suffix(".png"),dpi=210)
    fig.savefig(path.with_suffix(".pdf"),metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__ == "__main__":
    plot()
