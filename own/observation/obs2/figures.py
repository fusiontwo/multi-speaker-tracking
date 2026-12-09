"""Publication panels from the completed, measured experiment tables."""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib import ticker
import numpy as np
import pandas as pd
import experiment as e
from paper_figures import setup, DEFAULT_FONT, panel_legend, title
from evaluate import RT, GAPS
F=e.OUT/'figures'
F.mkdir(exist_ok=True)
setup(DEFAULT_FONT)
Y,B,R='#FCDA58','#2781C5','#F9716E'
CM=LinearSegmentedColormap.from_list('recovery',['#FFFFFF','#BCDDF3',B,'#114A78'])
ALL_MICS = 'All 16 mics'
FIXED_FOUR = 'Same 4 mics'
LEVEL_MODEL = 'Model selects 4 (16 mic levels)'
SCORE_SEATS = 'Score each seat'
SCORE_PAIRS = 'Score seat pairs'
PLAYBACK_GAP = 'Difference between playback levels (dB)'


def finish(fig,name):
    for ext in ('png','pdf'):
        fig.savefig(F/f'{name}.{ext}',dpi=600,bbox_inches='tight',pad_inches=.035)
    plt.close(fig)


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#CCCCCC',lw=.4)


def fig1(m):
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.45),sharey=True)
    for ax,method in zip(axes,['individual','joint']):
        d=m[(m.method==method)&(m.group=='test')]
        for name,label,color,mark,ls in [
            ('random','Random selection', '#746540','o','--'),
            ('pilot_proximity_nearest','Near estimated seats',R,'^','--'),
            ('oracle_proximity_nearest','Near true seats','#8E4948','v',':'),
            ('fixed_dev','Best fixed set in training',B,'s','-'),
            ('oracle','Best per window (uses true seats)','#252525','D',':')]:
            v=d[d.policy==name].sort_values('k')
            ax.plot(v.k,v.both*100,color=color,marker=mark,ms=3.8,lw=1.1,ls=ls,label=label)
        full=d[d.policy=='full'].both.iloc[0]*100
        ax.scatter([16],[full],marker='*',s=80,c=Y,edgecolors='black',linewidths=.75,zorder=6,label=ALL_MICS)
        grid(ax)
        ax.set(xticks=[2,3,4,6,8,12,16],xlabel='Microphones used to locate speakers',ylim=(-2,106),yticks=[0,25,50,75,100])
    title(axes[0],f'(a)  {SCORE_SEATS}')
    title(axes[1],f'(b)  {SCORE_PAIRS}')
    axes[0].set_ylabel('Both seats correct (%)')
    panel_legend(axes[1], loc='lower center', ncols=2, handlelength=1.4)
    fig.subplots_adjust(left=.075,right=.99,bottom=.18,wspace=.13)
    finish(fig,'fig1-channel-count')


def fig2(s):
    fig,ax=plt.subplots(figsize=(3.45,2.12))
    for col,name,c in [('individual',SCORE_SEATS,Y),('joint',SCORE_PAIRS,B)]:
        x=s[col].sort_values().to_numpy()*100
        ax.step(x,np.arange(1,len(x)+1)/len(x)*100,where='post',label=name,color=c,lw=1.7)
    ax.set(xlabel='Both seats correct (%)',ylabel='Four-mic sets at or below\nthis accuracy (%)',ylim=(-2,103))
    grid(ax)
    panel_legend(ax, loc='upper left')
    finish(fig,'fig2-subset-distribution')


def fig3(s):
    fig,axes=plt.subplots(1,2,figsize=(5.3,2.45),sharey=True)
    for ax,idx,name,color in [(axes[0],s.joint.idxmax(),'(a)  Best four mics',B),(axes[1],s.joint.idxmin(),'(b)  Worst four mics',R)]:
        row=s.loc[idx]
        active=list(map(int,row.channels.split('+')))
        pos=e.POS*100
        for i,(x,y) in enumerate(pos,1):
            ax.scatter(x,y,s=160,c=color if i in active else 'white',edgecolors='black',lw=.8)
            ax.text(x,y,str(i),ha='center',va='center',fontsize=7)
        ax.set(aspect='equal',xlim=(-8.2,8.2),ylim=(-8.2,8.2),xticks=[-6.3,0,6.3],yticks=[-6.3,0,6.3],xlabel='Mic position, x (cm)')
        title(ax,f'{name} ({100*row.joint:.1f}% correct)')
    axes[0].set_ylabel('Mic position, y (cm)')
    fig.subplots_adjust(wspace=.1)
    finish(fig,'fig3-array-geometries')


def fig4(m):
    fig,axes=plt.subplots(1,3,figsize=(7.1,1.95),sharey=True)
    for panel,ax,policy,name in zip('abc',axes,['full','fixed_dev','envelope_ridge'],[ALL_MICS,FIXED_FOUR,LEVEL_MODEL]):
        q=m[(m.k==4)&(m.method=='joint')&(m.policy==policy)].set_index('group')
        vals=np.array([[100*q.loc[f'gap{g}-adj{a}','both'] for g in range(5)] for a in [1,0]])
        im=ax.imshow(vals,vmin=0,vmax=100,cmap=CM,aspect='auto')
        for (i,j),v in np.ndenumerate(vals):
            ax.text(j,i,f'{v:.0f}',ha='center',va='center',fontsize=8,color='white' if v>65 else 'black')
        ax.set(xticks=range(5),xticklabels=GAPS,yticks=[0,1],yticklabels=['Adjacent seats','Nonadjacent seats'])
        ax.tick_params(axis='x',labelsize=7)
        title(ax,f'({panel})  {name}')
    fig.subplots_adjust(left=.14,right=.99,top=.84,bottom=.53,wspace=.12)
    fig.text(.56,.30,PLAYBACK_GAP,ha='center')
    cb=fig.colorbar(im,cax=fig.add_axes([.34,.17,.39,.045]),orientation='horizontal',ticks=[0,50,100])
    cb.set_label('Both seats correct (%)')
    finish(fig,'fig4-spacing-and-level')


def fig5(m):
    fig,axes=plt.subplots(1,2,figsize=(5.9,2.25),sharey=True)
    for ax,metric,label in zip(axes,['strong','weak'],['(a)  Louder voice','(b)  Quieter voice']):
        for policy,name,c,ls,marker in [('full',ALL_MICS,'#252525',':','x'),('fixed_dev',FIXED_FOUR,B,'-','s'),('envelope_ridge',LEVEL_MODEL,R,'--','o')]:
            sub=m[(m.k==4)&(m.method=='joint')&(m.policy==policy)].set_index('group')
            ax.plot(range(5),sub.loc[[f'gap{g}' for g in range(5)],metric]*100,label=name,c=c,ls=ls,marker=marker,ms=4)
        ax.set(xticks=range(5),xticklabels=GAPS,ylim=(0,105),yticks=[0,25,50,75,100],xlabel=PLAYBACK_GAP)
        grid(ax);title(ax,label)
    axes[0].set_ylabel('Windows with this seat identified (%)')
    for ax in axes:
        panel_legend(ax, loc='lower left')
    fig.subplots_adjust(left=.09,right=.99,bottom=.19,wspace=.13)
    finish(fig,'fig5-speaker-recall')


def fig6():
    w=pd.read_csv(RT/'windows.csv').merge(pd.read_csv(RT/'envelope_windows.csv'),on='end_frame',validate='one_to_one')
    w=w[w.test]
    times=w.end_frame.to_numpy()/e.m.FS
    # Densest 20 seconds, determined only by evaluated timestamps.
    j=np.argmax(np.searchsorted(times,times+20)-np.arange(len(times)))
    left=times[j]-.23; right=left+20.23
    w=w[(times>=times[j])&(times<times[j]+20)]
    fig,axes=plt.subplots(3,1,figsize=(7.1,3.65),sharex=True,gridspec_kw={'height_ratios':[1,1.45,.68]})
    for row in w.itertuples():
        x=row.end_frame/e.m.FS
        # One mark per 100-ms scoring tick, not a claim of continuous speech outside evaluated windows.
        for seat in [row.seat_a,row.seat_b]:axes[0].plot(x,seat,'s',ms=2.8,c=R)
        for mic in [i+1 for i in range(16) if row.subset_mask & (1<<i)]:axes[1].plot(x,mic,'s',ms=2.8,c=B)
        for i,flag in enumerate([row.fixed_hit,row.hit]):
            axes[2].plot(x,i,marker='s' if flag else 'x',ms=3,c=B if flag else R)
    axes[0].set(ylabel='Speaker’s seat',yticks=[1,3,5,7,9],ylim=(.4,9.6))
    axes[1].set(ylabel='Selected mic number',yticks=[1,4,8,12,16],ylim=(.3,16.7))
    axes[2].set(yticks=[0,1],yticklabels=[FIXED_FOUR,'Model selects 4'],ylim=(-.6,1.6),xlabel='Time in recording (s)',xlim=(left,right))
    # Place the outcome key between observations in the longest unscored gap.
    observed = w.end_frame.to_numpy() / e.m.FS
    gap = np.argmax(np.diff(observed))
    center = (observed[gap] + observed[gap + 1]) / 2
    panel_legend(axes[2], loc='center', bbox_to_anchor=(center,.5),
                 bbox_transform=axes[2].get_xaxis_transform(),
                 handles=[Line2D([],[],marker=m,c=c,ls='',ms=4,label=l)
                          for m,c,l in [('s',B,'Both seats correct'),('x',R,'Wrong seat pair')]])
    axes[2].xaxis.set_major_locator(ticker.MaxNLocator(7,integer=True))
    axes[2].ticklabel_format(axis='x',useOffset=False)
    fig.subplots_adjust(hspace=.15)
    finish(fig,'fig6-temporal-utility')


def fig7(m):
    timings=pd.read_csv(RT/'timing.csv').set_index('method')
    timings.loc['Level ridge 4','median_ms']=pd.read_csv(RT/'envelope_timing.csv').total_ms.median()
    fig,ax=plt.subplots(figsize=(4.65,2.6))
    policies = [
        ('Fixed 4', 'fixed_dev', FIXED_FOUR, B),
        ('Energy 4', 'energy', '4 loudest mics', '#C9691F'),
        ('Pilot near 4', 'pilot_proximity_nearest', '4 nearest to estimated seats', '#D4E6F3'),
        ('Level ridge 4', 'envelope_ridge', 'Ridge Regression', R),
        ('Full 16', 'full', ALL_MICS, 'black'),
    ]
    points = {}
    legend_handles = []
    for timing_key, policy, name, color in policies:
        row=timings.loc[timing_key]
        acc=m.query("k==4 and method=='joint' and group=='test' and policy==@policy").iloc[0].both
        points[policy] = (row.median_ms, acc*100)
        ax.scatter(*points[policy], color=color, marker='o', s=81,
                   label=name, edgecolors='black', linewidths=.8)
        legend_handles.append(Patch(facecolor=color, edgecolor='black', linewidth=.8, label=name))
    start, tip = points['full'], points['envelope_ridge']
    gap, head_length = 7.2, 7.0  # Marker-center clearance and head length, in points.
    # Start the dash pattern just inside the solid head so the two meet at every DPI.
    ax.annotate('', xy=start, xytext=tip, arrowprops=dict(
        arrowstyle='-', connectionstyle='arc3,rad=.09', color='#292929',
        linewidth=.9, linestyle=(0, (4.0, 5.0)), capstyle='round',
        shrinkA=gap + head_length - 1.2, shrinkB=gap))
    ax.annotate('', xy=tip, xytext=start, arrowprops=dict(
        arrowstyle=f'-|>,head_length={head_length},head_width=2.75', mutation_scale=1,
        connectionstyle='arc3,rad=-.09', facecolor='#292929', edgecolor='none',
        linewidth=0, shrinkA=gap, shrinkB=gap))
    ax.set(xlabel='Median CPU time per window (ms)',ylabel='Both seats correct (%)',ylim=(48,88))
    grid(ax)
    panel_legend(ax, loc='upper right', handles=legend_handles, handlelength=1.6, handleheight=.85)
    finish(fig,'fig7-cost-accuracy')


if __name__=='__main__':
    metrics=pd.concat([pd.read_csv(p) for p in RT.glob('metrics-*.csv')])
    assert metrics.k.nunique()==7
    metrics=pd.concat([metrics,pd.read_csv(RT/'envelope_metrics.csv')])
    s=pd.read_csv(RT/'subsets-4.csv')
    heldout=pd.read_csv(RT/'heldout_strata.csv')
    fig1(metrics);fig2(s);fig3(s);fig4(heldout);fig5(heldout);fig6();fig7(metrics)
