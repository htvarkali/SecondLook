"""Generate the personalization figure from the aggregate archive, headless."""
import json
import os

os.environ.setdefault('SOURCE_DATE_EPOCH', '0')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from analysis_online import calculate, read
from personalize import ROOT, CADENCES


def main():
    study = calculate(*read())['decisions']
    bounds = json.loads((ROOT/'bounds.json').read_bytes())
    x = np.arange(len(CADENCES))
    ink, muted, grid = '#192d40', '#486072', '#dee5eb'
    palette = {'Dirty':'#126a74', 'Stack':'#91532a', 'Jump':'#665494', 'Wait':'#123d5d'}
    mpl.rcParams.update({'font.size':10, 'axes.labelcolor':muted, 'xtick.color':muted,
                         'ytick.color':muted, 'text.color':ink, 'pdf.fonttype':42})
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.1, 3.54))
    fig.subplots_adjust(left=.08, right=.985, bottom=.29, top=.85, wspace=.3)
    for ax, heading in [(left, 'A   User refreshes, thousands'), (right, 'B   Time saved by Wait')]:
        ax.set_title(heading, loc='left', fontsize=11.6, weight='bold', pad=12)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=grid, lw=.8)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_xticks(x, CADENCES)
        ax.set_xlim(-.43, 2.43)
        ax.set_xlabel('Events between checks', labelpad=6)
    for i, method in enumerate(('Dirty','Jump','Wait')):
        vals = [study[str(c)]['table'][method]['rows']/1000 for c in CADENCES]
        left.bar(x+(i-1)*.22, vals, .195, color=palette[method], label=method)
    low = [sum(v['optimal'] for v in bounds if v['cadence']==c)/1000 for c in CADENCES]
    left.hlines(low, x-.34, x+.34, lw=1.6, colors='black', linestyles='dashed')
    left.set_ylim(0, 236)
    left.set_yticks([0,50,100,150,200])
    right.axhline(0, color=ink, lw=.9)
    right.axhline(3, color=muted, lw=.9, ls=':')
    for i, (method, shape) in enumerate(zip(('Dirty','Stack','Jump'), ('o','s','D'))):
        series = [study[str(c)]['primary'][method] for c in CADENCES]
        a, b, d = np.array([[v[k] for k in ('time','lower','upper')] for v in series]).T
        right.errorbar(x+(i-1)*.2, a, yerr=[a-b,d-a], capsize=3, color=palette[method],
                       marker=shape, markersize=5, ls='none', lw=1.4, label=method)
    right.set_yticks([-3,0,3,6,9,12])
    right.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:.0f}%'))
    right.set_ylim(-3.6,13.6)
    handles, labels = left.get_legend_handles_labels()
    left.legend(handles+[Line2D([], [], color='black', ls='--')], labels+['Minimum'],
                loc='upper center', bbox_to_anchor=(.48,-.31), ncol=4, borderaxespad=0,
                frameon=False, handlelength=1.05, handletextpad=.4, columnspacing=.95, fontsize=9)
    right.legend(loc='upper center', bbox_to_anchor=(.50,-.31), ncol=3, frameon=False,
                 handlelength=1.05, handletextpad=.5, columnspacing=1.4, borderaxespad=0, fontsize=9)
    for ext in ('pdf', 'png'):
        fig.savefig(ROOT.parent/'figures'/('online.'+ext), dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
