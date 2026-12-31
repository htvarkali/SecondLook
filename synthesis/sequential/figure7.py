"""Plot the 48 planned comparisons, with no selection of a winning control."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import segment_report as report


def main():
    _,results=report.analyze()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'pdf.fonttype':42,'axes.unicode_minus':True})
    fig,axes=plt.subplots(1,4,figsize=(8.3,5.5),sharex=True,sharey=True)
    fig.subplots_adjust(left=.172,right=.99,bottom=.13,top=.91,wspace=.09)
    grouped=[row['key'] for row in results if row['control']=='Block']
    keys=[k for kind in ('burst','variable','mixed') for k in grouped if k.endswith(kind)]
    y=np.array([i+(i//4)*1.05 for i in range(12)])
    labels=[('CIFAR' if k.startswith('cifar') else 'Tiny')+' · '+k.split('-')[1] for k in keys]
    colors=['#006663','#195ba2','#904509']
    for j,(ax,control) in enumerate(zip(axes,('Block','Winner','Envelope','Rank'))):
        data={r['key']:r for r in results if r['control']==control}
        ax.set_title('vs '+control,fontsize=11.2,weight='bold',pad=7)
        ax.set_xlim(-24,64)
        ax.set_ylim(14.8,-1.8)
        for x in (-20,0,20,40,60):
            ax.axvline(x,color='#697482' if x==0 else '#dde3e8',lw=1.0 if x==0 else .55,zorder=-1)
        for i,k in enumerate(keys):
            r=data[k]
            color=colors[i//4]
            ax.plot((r['lo'],r['hi']),(y[i],y[i]),lw=1.55,color=color,solid_capstyle='round')
            ax.plot(r['point'],y[i],marker='o',mfc=color if r['passed'] else 'white',
                    ms=5.5,mec=color,mew=1.25)
        if j==0:
            for i,title in enumerate(['Burst','Variable','Mixed']):
                ax.text(-.69,y[i*4]-1.04,title,weight='bold',color=colors[i],va='center',
                        transform=ax.get_yaxis_transform(),fontsize=11)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks([-20,0,20,40,60])
        ax.set_yticks(y,labels)
        ax.tick_params(length=0,pad=3.5,labelsize=9.6)
    fig.supxlabel('Time per first crossing saved by Segment (%)',fontsize=11,y=.019)
    root=report.HERE.parent/'figures'/'expiry'
    fig.savefig(root.with_suffix('.pdf'),metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(root.with_suffix('.png'),dpi=210)
    plt.close(fig)


if __name__=='__main__':
    main()
