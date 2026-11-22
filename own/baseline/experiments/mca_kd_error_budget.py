"""Decompose the change in DER after five-epoch session-wise adaptation using the native numerators."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation.io import digest
from experiments.figures import plt,save as figure
from scripts.serial_experiments import save


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['dev','test'],required=True);ap.add_argument('--first',action='store_true');a=ap.parse_args()
    base=Path('results/metrics/mca_five_epoch_local_teacher')/a.split
    folder=base/('failure_first' if a.first else 'failure_all')
    turns=json.loads((folder/'summary.json').read_text())
    inputs=json.loads((base/('first.json' if a.first else 'summary.json')).read_text())
    frame=[]
    for p in sorted(base.glob('*/complete.json')):
        z=json.loads(p.read_text());sid=z['session']
        if sid not in inputs['receipts']:continue
        if inputs['receipts'][sid]!=digest(p):raise ValueError('Changed checkpoint evaluation')
        for state,m in z['metrics'].items():
            frame.append(dict(session=sid,state=state,
                miss_s=m['miss_seconds'],fa_s=m['false_alarm_seconds'],confusion_s=m['confusion_seconds'],reference_s=m['reference_speaker_seconds']))
    df=pd.DataFrame(frame)
    if df.session.nunique()!=turns['recordings'] or len(df)!=2*turns['recordings']:raise ValueError('Incomplete paired adaptation')
    grouped=df.groupby('state')[['miss_s','fa_s','confusion_s','reference_s']].sum()
    metrics=['miss_s','fa_s','confusion_s'];values=100*grouped[metrics].div(grouped.reference_s,axis=0)
    for name in ['before','after']:
        if abs(values.loc[name].sum()-100*turns[name+'_DER'])>1e-8:raise ValueError('Component percentages do not sum to DER')
    tag='mca_KD_'+a.split+('_first' if a.first else '_all')+'_error_change'
    fig,axes=plt.subplots(1,2,figsize=(6.6,2.25),layout='constrained',gridspec_kw={'width_ratios':[1,1.5]})
    base_y=np.arange(2);offset=np.zeros(2)
    colors=['#267487','#ac603c','#786894'];names=['Miss','False alarm','Confusion']
    for key,label,color in zip(metrics,names,colors):
        x=values.loc[['before','after'],key].to_numpy()
        axes[0].barh(base_y,x,left=offset,color=color,height=.52,label=label)
        offset+=x
    axes[0].invert_yaxis();axes[0].set(yticks=base_y,yticklabels=['Before','After'],xlabel='Diarization error (%)')
    change=values.loc['after']-values.loc['before']
    axes[1].axvline(0,color='#555',lw=.8)
    for i,key in enumerate(metrics):
        axes[1].hlines(i,0,change[key],color=colors[i],lw=2.2);axes[1].scatter(change[key],i,s=23,color=colors[i])
    axes[1].set(yticks=np.arange(3),yticklabels=names,xlabel='After − before (percentage points)')
    axes[1].invert_yaxis()
    for ax in axes:ax.grid(axis='x',alpha=.19)
    figure(fig,tag,f"Native NIST-checked diarization error components on {turns['recordings']} LibriCSS {a.split} recording(s). The same speaker discovery, physical audio, threshold and scoring region are used before and after five recording-specific adaptation epochs with a separately trained local teacher. Left, components sum to pooled DER using reference speaker-seconds. Right, signed change per component. A lower total can coexist with more missed speaker time. Recording-specific training and evaluation here form transductive adaptation. One recording provides no between-recording uncertainty estimate.",df)
    save(folder/'error_components.json',dict(cohort=turns['recordings'],figure=tag,source_sha256=digest(folder/'summary.json'),
        component_percent=values.to_dict('index'),difference_pp=change.to_dict(),table_sha256=digest(Path('results/tables')/(tag+'.csv'))))


if __name__=='__main__':main()
