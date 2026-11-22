"""Show changes against channel zero for the measured raw-array fusion subsets."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation.io import digest
from experiments.figures import plt,save
from scripts.serial_experiments import save as receipt


def main():
    p=argparse.ArgumentParser()
    p.add_argument('cohort',choices=['dev/scores','test/scores_first_pair','test/scores'])
    cohort=p.parse_args().cohort
    dest=Path('results/metrics/notsofar_channel_fusion')/cohort
    summary=json.loads((dest/'summary.json').read_text())
    if digest(dest/'device_scores.csv')!=summary['table_sha256']:raise ValueError('Changed per-device scores')
    df=pd.read_csv(dest/'device_scores.csv')
    cfg=json.loads(Path('configs/notsofar_channel_fusion.json').read_text())
    labels=[','.join(map(str,v)) for v in cfg['subsets']]
    names=['ch_'+v.replace(',','_') for v in labels]
    metrics={r['profile']:r for r in summary['profiles']}
    fig,axes=plt.subplots(1,2,figsize=(6.4,3.65),sharey=True,layout='constrained')
    for ax,metric,title in zip(axes,['DER','tcpWER'],['Diarization error','Speaker-attributed word error']):
        base=metrics['ch_0'][metric]
        x=[100*(metrics[n][metric]-base) for n in names]
        ax.axvline(0,color='#788081',lw=.8)
        for i,(v,members) in enumerate(zip(x,cfg['subsets'])):
            color={1:'#2b7183',2:'#a55e3d',4:'#797096',7:'#386c42'}[len(members)]
            ax.hlines(i,0,v,color=color,lw=1.3)
            ax.scatter(v,i,s=20,color=color,zorder=3)
        ax.set_title(title,fontsize=10);ax.set_xlabel('Change from mic 0 (pp)');ax.grid(axis='x',alpha=.23)
    axes[0].set(yticks=np.arange(len(names)),yticklabels=labels,ylabel='Physical microphones')
    axes[0].invert_yaxis()
    name='notsofar_nsd_fusion_'+cohort.replace('/','_')
    save(fig,name,f"Native multichannel NSD probability fusion over {summary['devices']} arrays in {summary['meetings']} NOTSOFAR meeting(s). Each horizontal segment measures the change from microphone zero in percentage points. Every microphone has its own acoustic features and i-vectors, with the same speaker slots established from microphone zero. All subsets receive the same original Whisper word sequence. DER uses all scored speaker time and tcpWER uses the organizer’s five-second collar. Each point pools the arrays in this cohort.",df)
    receipt(dest/'figure.json',dict(figure=name,summary_sha256=digest(dest/'summary.json'),table_sha256=digest(Path('results/tables')/(name+'.csv'))))


if __name__=='__main__':main()
