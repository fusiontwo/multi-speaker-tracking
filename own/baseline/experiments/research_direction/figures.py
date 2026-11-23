"""Rebuild vector masters, 600 dpi PNG and the numeric tables used by each panel."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .common import OLD,OUT,read
from .score import bootstrap

DEST=OUT/'figures'
BLUE='#275980';RUST='#ae542e';TEAL='#24756a';GRAY='#535961'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':.7,'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'research-direction-20261123','savefig.facecolor':'white'})


def save(fig,name,caption,table):
    for ext in ['pdf','svg','png']:
        target=DEST/f'{name}.{ext}'
        metadata={'Date':None} if ext=='svg' else {'CreationDate':None,'ModDate':None} if ext=='pdf' else {}
        fig.savefig(target,dpi=600,bbox_inches='tight',pad_inches=.045,metadata=metadata)
        if ext=='svg':
            target.write_text('\n'.join(line.rstrip() for line in target.read_text().splitlines())+'\n')
    plt.close(fig)
    (DEST/(name+'.txt')).write_text(caption+'\n')
    table.to_csv(DEST/(name+'.csv'),index=False)


def discovery(d):
    fig,ax=plt.subplots(1,2,figsize=(7.05,2.52),layout='constrained')
    strata=[('No overlap',lambda x:x.overlap_ratio==0),('≥75% overlap',lambda x:x.overlap_ratio>=.75),
            ('Return <30 s',lambda x:(x.gap>=0)&(x.gap<30)),('Return ≥30 s',lambda x:x.gap>=30)]
    t=pd.read_csv(OLD/'paired_activity_turns.csv.gz').query("dataset=='notsofar'").copy()
    t['one']=1;rows=[]
    for j,(label,select) in enumerate(strata):
        sub=t[select(t)]
        rate,lo,hi=bootstrap(sub,'utterance_miss','one')
        ax[0].errorbar(rate*100,j,xerr=[[100*(rate-lo)],[100*(hi-rate)]],color=BLUE,fmt='o',ms=5,capsize=3)
        rows.append(dict(panel='a',condition=label,count=int(sub.utterance_miss.sum()),n=len(sub),rate=rate,lo=lo,hi=hi))
    ax[0].set(yticks=range(4),yticklabels=[z[0] for z in strata],ylim=(3.55,-.55),xlim=(0,70),xlabel='Severely missed turns (%)')
    ax[0].set_title('(a) Which turns are missed?',loc='left',fontsize=9,fontweight='bold')
    for i,(label,q) in enumerate([('No active slot',d[d.base_k==0]),('One active slot',d[d.base_k==1])]):
        for side,col,color in [(1,'gain',TEAL),(-1,'damage',RUST)]:
            v=int(q[col].sum())
            ax[1].barh(i,side*v,color=color,height=.45,hatch='' if side==1 else '//',edgecolor='white',linewidth=.4)
            ax[1].text(side*(v+2),i,str(v),va='center',ha='left' if side==1 else 'right',fontsize=8)
            rows.append(dict(panel='b',condition=label+' '+col,count=v,n=len(q)))
    ax[1].axvline(0,color=GRAY,lw=.7);ax[1].set(yticks=[0,1],yticklabels=['No active slot','One active slot'],
           xlim=(-110,45),ylim=(1.6,-.6),xlabel='False additions  ←   ID-blocks   →  Correct')
    ax[1].set_title('(b) What does adding an ID change?',loc='left',fontsize=9,fontweight='bold')
    save(fig,'01_discovery','Figure 1. Eighteen previously exposed NOTSOFAR meetings. (a) An estimated, recording-mapped ID covers less than 5% of a reference turn. Bars are 95% meeting-bootstrap intervals. Overlap and return time define different strata. (b) Correct and false additional ID labels from the blind probe, scored at 1 s block midpoints. Leftward lengths count false additions. Panels have different units.',pd.DataFrame(rows))


def identity():
    fig,ax=plt.subplots(figsize=(5.55,2.75),layout='constrained')
    s=read(OUT/'pilot_summary.json');rows=[];modes=['keep','acoustic','spatial','fusion']
    for i,(event,title,color,fmt) in enumerate([('all eligible','All eligible (2,244 blocks)',BLUE,'o'),('long','Long returns (35 blocks)',RUST,'s')]):
        vals=[next(r for r in s['identity'] if r['event']==event and r['policy']==m) for m in modes]
        a=np.array([r['accuracy'] for r in vals])*100
        ax.errorbar(a[:,0],np.arange(4)+(-.12 if i==0 else .12),xerr=[a[:,0]-a[:,1],a[:,2]-a[:,0]],fmt=fmt,color=color,ms=4,capsize=2.5,label=title)
        rows.extend(dict(event=event,policy=m,n=r['bins'],correct=r['correct'],rate=rate,lo=lo,hi=hi) for m,r,(rate,lo,hi) in zip(modes,vals,a))
    ax.set(yticks=range(4),yticklabels=['Keep NSD ID','Voice x-vector','Spatial IPD','Equal fusion'],ylim=(3.5,-.5),xlim=(42,102),xlabel='Correct speaker ID (%)')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.24),ncol=2,frameon=False);ax.grid(axis='x',alpha=.18)
    save(fig,'02_identity','Figure 2. Previously estimated singleton IDs are a strong control. Voice, phase and their fixed fusion query the same gallery of earlier predicted singleton blocks. Long returns are reference turns following at least 30 s of silence, scored within the first 2 s. Error bars are 95% meeting-bootstrap intervals; the paired differences used for decisions are in pilot_summary.json.',pd.DataFrame(rows))


def budget():
    tab=pd.read_csv(OUT/'budget.csv');rows=[];fig,ax=plt.subplots(figsize=(5.5,2.8),layout='constrained')
    policies=[('Best fixed, session order',BLUE,'o'),('Signal rule',TEAL,'s'),('Best fixed + oracle admission',GRAY,'^'),('Dynamic oracle',RUST,'D')]
    for name,color,marker in policies:
        vals=[]
        for cap,g in tab.groupby('cap'):
            if name.startswith('Best fixed'):
                labels=['channel1','spatialnet','mca']
                if 'oracle' in name: labels=['oracle '+l for l in labels]
                rep=g[g.policy.isin(labels)].sort_values(['net','cost'],ascending=[False,True]).iloc[0]
            else: rep=g[g.policy==('input rank' if name=='Signal rule' else 'oracle dynamic')].iloc[0]
            vals.append(rep.net);rows.append(dict(curve=name,cap=cap,policy=rep.policy,net=rep.net,charged_seconds=rep.cost))
        ax.plot(range(4),vals,marker=marker,ms=5,lw=1.3,color=color,ls='--' if 'oracle' in name.lower() else '-',label=name)
    ax.set(xticks=range(4),xticklabels=['40','150','400','1,000'],ylim=(-.2,10.8),xlabel='Additional elapsed-time cap across 18 crops (s)',ylabel='Exact recoveries − damaged turns')
    ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=6));ax.grid(axis='y',alpha=.2);ax.legend(fontsize=7,frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.24))
    save(fig,'03_budget','Figure 3. Net exact-transcript recovery under equal additional processing-time caps on 18 NOTSOFAR clips. Each clip admits at most one of three target-free actions. The best single arm is an evaluation comparator. Dashed lines use outcome-aware admission; the signal rule only sees block-end speech activity and covariance rank, with recorded operation costs used by the budget replay. Cap positions are categorical.',pd.DataFrame(rows))


def residual():
    a=read(OUT/'pilot_summary.json')['activity'][0]
    b=read(OUT/'residual_summary.json')
    tab=pd.DataFrame([dict(probe='SCM rank',detected=a['detected'],gain=a['gain'],false=a['damage']),
                      dict(probe='Projected residual',detected=b['hit'],gain=b['gain'],false=b['damage'])])
    fig,ax=plt.subplots(1,2,figsize=(6.8,2.55),layout='constrained')
    for i,r in tab.iterrows():
        color=[BLUE,TEAL][i]
        ax[0].barh(i,100*r.detected/880,height=.45,color=color)
        ax[0].text(100*r.detected/880+.5,i,f'{r.detected}/880',va='center')
        ax[1].barh(i,-r['false'],height=.45,color=RUST,hatch='//',edgecolor='white',linewidth=.4)
        ax[1].barh(i,r.gain,height=.45,color=color)
        ax[1].text(-r['false']-5,i,str(r['false']),ha='right',va='center',fontsize=8)
        ax[1].text(r.gain+5,i,str(r.gain),va='center')
    for a in ax:a.set_ylim(1.5,-.5)
    ax[0].set(yticks=[0,1],yticklabels=tab.probe,xlim=(0,31),xlabel='Undercount recall (%)')
    ax[0].set_title('(a) Detected undercounts',loc='left',fontsize=9,fontweight='bold')
    ax[1].set(yticks=[0,1],yticklabels=['',''],xlim=(-305,138),xlabel='False additions  ←   ID-blocks   →  Correct')
    ax[1].axvline(0,color=GRAY,lw=.7);ax[1].set_title('(b) Emitted speaker labels',loc='left',fontsize=9,fontweight='bold')
    save(fig,'04_residual','Figure 4. Projecting out the past estimated active speaker direction detects more undercounted blocks but emits more false IDs. Both gates use a development-only 90th-percentile threshold and the same downstream identity and birth logic. Projection was added as an exploratory sensitivity analysis after inspecting the rank probe. Counts are paired over the same 18 meetings.',tab)


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    discovery(pd.read_csv(OUT/'scored_blocks.csv.gz').query("split=='test'"))
    identity()
    budget()
    residual()
