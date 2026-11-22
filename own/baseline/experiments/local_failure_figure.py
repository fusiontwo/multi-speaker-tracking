"""Held-out speaker and turn misses of the frozen local TA, from the complete census."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    data=pd.read_csv('results/tables/local_failure_strata.csv')
    root=Path('results/figures/local_closeout')
    root.mkdir(parents=True,exist_ok=True)
    plots=[
        ('spk_s','low_recall','Speaker speaking time (s)',['≤10','10–30','30–60','60–120','>120'],
         'Missed speakers (%)'),
        ('overlap','miss','Overlapped fraction of utterance (%)',['0','0–25','25–50','50–75','75–100'],
         'Missed utterances (%)')]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'local-speaker-failure-phase1',
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.85),layout='constrained')
    used=[]
    for ax,(feature,outcome,title,labels,y_label) in zip(axes,plots):
        for name,mark,col,offset in [('libricss','o','#23667c',-.105),('notsofar','s','#a24d32',.105)]:
            g=data[(data.dataset==name)&(data.split=='test')&(data.feature==feature)&(data.outcome==outcome)].copy()
            left=g.bin.str.extract(r'\(([^,]+),')[0].astype(float)
            x=np.searchsorted(([0,10,30,60,120] if feature=='spk_s' else [-.0001,0,.25,.5,.75]),left,side='right')-1
            x=np.clip(x,0,4)
            y=g.rate.to_numpy()*100
            errs=np.maximum(0, np.array([y-g.ci_low.to_numpy()*100,g.ci_high.to_numpy()*100-y]))
            ax.errorbar(x+offset,y,yerr=errs,fmt=mark,markersize=4.6,color=col,capsize=2.4,linewidth=1.2,
                        label='LibriCSS test' if name=='libricss' else 'NOTSOFAR test')
            g['axis_bin']=[labels[i] for i in x];used.append(g)
        ax.set_xticks(range(5),labels);ax.set_xlim(-.4,4.4);ax.set_ylim(-3,105)
        ax.set(xlabel=title,ylabel=y_label,yticks=range(0,101,25));ax.grid(axis='y',linewidth=.55,color='#cfd7da');ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='outside upper center',frameon=False)
    stem=root/'local_failure_profile'
    metadata={'pdf':{'CreationDate':None,'ModDate':None},'svg':{'Date':None},'png':{}}
    for ext,meta in metadata.items():
        fig.savefig(stem.with_suffix('.'+ext),metadata=meta,dpi=450,bbox_inches='tight',pad_inches=.045)
    plt.close(fig)
    pd.concat(used).to_csv(stem.with_suffix('.csv'),index=False)
    stem.with_suffix('.caption.txt').write_text('Frozen local EEND-TA on all 54 LibriCSS and 129 NOTSOFAR test recordings. Left, the denominator is distinct reference speakers per recording. Right, the denominator is reference utterances. A miss covers less than 5% of the reference speaker or utterance time under the session-wide identity mapping. Bars are 95% intervals from 2,000 parent-session or meeting resamples. Empty bins have no marker. Positive overlap bins include their upper endpoint. Audio conditions and speaker activity can covary.\n')


if __name__=='__main__':main()
