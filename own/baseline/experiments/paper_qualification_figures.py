"""Draw the paper comparisons from scored, complete cohorts."""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from evaluation.io import read_jsonl

M=Path('results/metrics/paper_qualification')
F=Path('results/figures/paper_qualification')
T=Path('results/tables')
INK='#1d2b36'
RAW='#697887'
BLIND='#007875'
ORACLE='#bd5b21'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.3,'axes.labelcolor':INK,'text.color':INK,
                     'axes.edgecolor':'#a5afb4','axes.linewidth':.6,'xtick.color':INK,'ytick.color':INK,
                     'axes.spines.right':False,'axes.spines.top':False,'pdf.fonttype':42,'svg.fonttype':'none',
                     'savefig.facecolor':'white','svg.hashsalt':'paper-qualification-v1',
                     'xtick.labelsize':7.5,'ytick.labelsize':7.5})


def dump(fig,name,caption):
    F.mkdir(parents=True,exist_ok=True)
    for fmt in ('pdf','svg','png'):
        meta={'pdf':{'CreationDate':None,'ModDate':None},'svg':{'Date':None},'png':{}}[fmt]
        fig.savefig(F/f'{name}.{fmt}',dpi=360,bbox_inches='tight',pad_inches=.055,metadata=meta)
    plt.close(fig)
    (F/f'{name}.caption.txt').write_text(caption+'\n')


def panel(ax,title):
    ax.set_title(title,loc='left',fontsize=9.2,fontweight='bold',pad=8)
    ax.set_axisbelow(True)


def spatial():
    fig,axes=plt.subplots(1,2,figsize=(7.35,2.85),gridspec_kw={'width_ratios':[1,1.12]})
    fig.subplots_adjust(wspace=.42,top=.82,bottom=.22)
    rows=[]
    for i,split in enumerate(('dev','test')):
        group=json.loads((M/'spatialnet'/split/'scores.json').read_text())['cohorts']['release']
        m=group['metrics']
        for pos,key in enumerate(('raw','2100_energy','2100_oracle','10000_energy','10000_oracle')):
            y=100*m[key]['WER']
            c=RAW if key=='raw' else BLIND if key.endswith('energy') else ORACLE
            x=i+(pos-2)*.142
            axes[0].scatter(x,y,edgecolors=c,s=28,marker=['s','o','D','o','D'][pos],facecolors='white' if pos in (1,2) else c,zorder=3)
            above=pos in (1,2,3)
            axes[0].text(x,y+(.52 if above else -.68),f'{y:.1f}',ha='center',va='bottom' if above else 'top',fontsize=6.3)
            rows.append(y)
        for a,b in [(1,2),(3,4)]:
            axes[0].plot([i+(a-2)*.142,i+(b-2)*.142],rows[-5:][a:b+1],color='#a8b3b8',lw=.8,zorder=1)
    axes[0].set(xlim=(-.5,1.5),ylim=(min(rows)-2.3,max(rows)+2.3),ylabel='Word error rate (%)',
                xticks=[0,1],xticklabels=['Dev\n544 excerpts','Test\n4,479 excerpts'])
    axes[0].grid(axis='y',color='#e2e6e8',lw=.6)
    panel(axes[0],'(a)  Shared ASR operating point')
    rows=read_jsonl(M/'spatialnet/test/paired.jsonl')
    parents=sorted({r['parent'] for r in rows})
    for j,p in enumerate(parents):
        subset=[r for r in rows if r['parent']==p]
        words=sum(r['words'] for r in subset)
        gain=[100*sum(sum(r['edits']['raw'])-sum(r['edits']['10000_'+k]) for r in subset)/words for k in ('energy','oracle')]
        axes[1].plot(gain,[j,j],lw=1.2,color='#a8b3b8')
        for g,col,symbol in zip(gain,(BLIND,ORACLE),('o','D')):
            axes[1].scatter(g,j,s=18,c=col,marker=symbol,zorder=3)
    axes[1].axvline(0,color=RAW,lw=.7,ls='--')
    axes[1].grid(axis='x',color='#e2e6e8',lw=.6)
    axes[1].set(yticks=range(len(parents)),yticklabels=[p.split(':')[-1] for p in parents],
                ylim=(len(parents)-.4,-.6),xlabel='Raw WER minus 10k WER (pp)')
    panel(axes[1],'(b)  Test gain by parent session')
    handles=[Line2D([],[],ls='',marker=m,ms=5,mfc=c,mec=c,label=l) for m,c,l in [('s',RAW,'Raw channel'),('o',BLIND,'Energy selection'),('D',ORACLE,'Reference oracle')]]
    fig.legend(handles=handles,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.50,1.04),fontsize=8)
    dump(fig,'spatialnet_selection','LibriCSS excerpts use the release utterance boundaries and the same BLSTM/Kaldi decoder. Circles select the maximum-energy output without a transcript. Diamonds select the output with fewer reference word errors. Open and filled model symbols denote 2,100 and 10,000 updates. Population WER is word-weighted. The nine paired test gains each use one distinct parent session. Positive gain indicates fewer word errors.')


def mca():
    with (T/'paper_mca_meetings.csv').open() as f:
        rows=[r for r in csv.DictReader(f) if r['role'] in ('earlier_independent','additional_independent')]
    summary=json.loads((M/'mca/scores.json').read_text())['cohorts']['fresh']
    fig,axes=plt.subplots(1,2,figsize=(7.25,2.72),gridspec_kw={'width_ratios':[1.35,1]})
    fig.subplots_adjust(wspace=.35,bottom=.23,top=.79)
    for i,r in enumerate(rows):
        vals=[float(r[k+'_tcpWER'])*100 for k in ('raw','separated')]
        axes[0].plot(vals,[i]*2,lw=1.4,color='#b5bfc3')
        for v,c,s in zip(vals,(RAW,BLIND),('s','o')):
            axes[0].scatter(v,i,c=c,marker=s,s=28,zorder=3)
    axes[0].axhline(.5,color='#ccd3d6',lw=.6,ls='--')
    axes[0].set(yticks=range(len(rows)),yticklabels=[r['session'].replace('MTG_','') for r in rows],ylabel='Meeting ID',
                ylim=(len(rows)-.5,-.5),xlabel='Time-constrained cpWER (%)',xlim=(0,max(100,max(float(r['raw_tcpWER'])*100 for r in rows)+4,max(float(r['separated_tcpWER'])*100 for r in rows)+4)))
    panel(axes[0],'(a)  Paired estimated-RTTM recognition')
    x=np.arange(3)
    for j,(arm,c) in enumerate([('raw',RAW),('separated',BLIND)]):
        v=[100*summary[arm][e]/summary['words'] for e in ('insertions','deletions','substitutions')]
        rect=axes[1].bar(x+(j-.5)*.34,v,width=.30,color=c,zorder=2)
        axes[1].bar_label(rect,fmt='%.1f',padding=2,fontsize=7)
    axes[1].set(xticks=x,xticklabels=['Insertion','Deletion','Substitution'],ylabel='Errors per 100 reference words')
    axes[1].margins(y=.20)
    axes[0].grid(axis='x',color='#e2e6e8',lw=.6);axes[1].grid(axis='y',color='#e2e6e8',lw=.6)
    panel(axes[1],'(b)  New cohort · pooled edits')
    fig.legend(handles=[Line2D([],[],ls='',marker=m,ms=5,color=c,label=l) for m,c,l in [('s',RAW,'Raw microphone'),('o',BLIND,'Local MCA separation')]],
               loc='upper center',bbox_to_anchor=(.51,1.03),ncol=2,frameon=False,fontsize=8)
    dump(fig,'mca_meetings',f'One physical seven-channel array per NOTSOFAR meeting. Both arms use identical estimated speaker tracks and sample boundaries, organizer Whisper Large-v3 and a five-second tcpWER collar. The meeting above the dashed line was the earlier independent test. The four other meetings were registered together before scoring. Panel (b) pools {summary["words"]:,} reference words from these four additional meetings.')


if __name__=='__main__':
    spatial()
    mca()
