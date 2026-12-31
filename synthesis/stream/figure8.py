"""Figure 4, using only archived evidence. Run inside synthesis/stream."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import report8 as report

mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False})


def plot(cells):
    fig = plt.figure(figsize=(7.15,3.75))
    ax = fig.add_axes([.254,.15,.585,.711])
    main = '#142d42'
    keys = [(d,k) for d in report.s.DATASETS for k in report.s.CELLS]
    y = np.array([5.4,4.4,3.4,2,1,0])
    ax.set_yticks(y,['HAR   Shuffle / 1','Shuffle / 4','File order / 1',
                     'ISOLET   Shuffle / 1','Shuffle / 4','File order / 1'])
    ax.set_ylim(-.55,5.95)
    left = min(c['low'] for c in cells.values())
    right = max(c['save'] for c in cells.values())
    gap = 20 if right-left>0.8 else 10
    a,b = gap*np.floor(100*left/gap),gap*np.ceil(100*right/gap)
    ax.set_xticks(np.arange(a,b+1,gap))
    ax.set_xlim(a-2,b+5)
    ax.tick_params(length=0,colors=main,pad=6)
    ax.xaxis.grid(True,color='#e1e7ea',lw=.7)
    ax.set_axisbelow(True)
    ax.axvline(0,lw=1.1,color='#455767')
    ax.axhline(2.7,color='#c4cfd5',lw=.65)
    ax.set_xlabel('Time saved against the fastest exact control (%)',color=main)
    for host,dy,col,mark,label in [('m1',.165,'#095487','o','Apple M1'),('linux',-.165,'#b24417','s','Linux x86')]:
        rows = [cells[host,*key] for key in keys]
        lower = [100*c['low'] for c in rows]
        point = [100*c['save'] for c in rows]
        ax.hlines(y+dy,lower,point,color=col,lw=1.25)
        ax.scatter(lower,y+dy,marker='|',s=20,color=col)
        ax.scatter(point,y+dy,marker=mark,s=29,color=col,label=label,zorder=3)
        for row,v in zip(rows,y+dy):
            ax.text(1.04,v,str(row['hits'])+'/24',color=col,fontsize=8.5,
                    transform=ax.get_yaxis_transform(),ha='left',va='center')
    ax.text(1.04,1.052,'Hits',transform=ax.transAxes,weight='bold',color=main)
    ax.legend(loc='lower left',bbox_to_anchor=(-.03,1.00),frameon=False,ncol=2,
              scatterpoints=1,handletextpad=.1,columnspacing=1.45)
    for ext in ('pdf','png'):
        metadata = {'CreationDate':None,'ModDate':None} if ext=='pdf' else {}
        fig.savefig(report.s.HERE.parent/'figures'/f'window.{ext}',dpi=225,metadata=metadata)
    plt.close(fig)


if __name__=='__main__':
    plot(report.summary(*report.load()))
