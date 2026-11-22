"""Plot the consequences of the measured prediction-only confidence rule."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluation.io import digest,read_jsonl
from experiments.figures import plt,save

ROOT=Path('results/metrics/spatialnet_selective_asr')


def main():
    summary=json.loads((ROOT/'summary.json').read_text())
    source=ROOT/'scored_utterances.jsonl'
    if digest(source)!=summary['ledger_sha256']:
        raise ValueError('Changed frozen outputs')
    rows=pd.DataFrame(read_jsonl(source))
    selected=rows[rows.triggered].copy()
    selected['relative_length']=selected.apply(lambda r:len(r['output'])/max(1,len(r['raw'])),axis=1)
    selected['delta']=selected.selected_errors-selected.raw_errors
    selected['empty']=selected.output.map(len)==0
    chart=[]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.2,2.8),layout='constrained')
    for empty,mark,color,lbl in [(True,'s','#ba704b','Empty transcript'),(False,'o','#286981','Contains words')]:
        s=selected[selected['empty']==empty]
        ax.scatter(100*s.relative_length,s.delta,marker=mark,color=color,s=26,label=lbl)
    ax.axhline(0,color='#66747a',ls=':',lw=.9);ax.set_xlabel('Selected / raw transcript length (%)')
    ax.set_ylabel('Change in word errors');ax.legend(frameon=False,fontsize=7)
    ax.grid(axis='y',alpha=.15)
    for _,r in selected.iterrows():
        chart.append(dict(panel='Selected utterance',utterance_id=r.utterance_id,relative_length=r.relative_length,
                          delta_errors=r.delta,empty=r['empty'],raw_margin=r.raw_margin,selected_margin=r.selected_margin))
    for stage,bin_col,loss,color,offset,mark in [('Raw','raw_calibration_bin','raw_errors','#286981',-.10,'o'),
                                                ('Selected','selected_calibration_bin','selected_errors','#ba704b',.10,'s')]:
        for i,g in rows.groupby(bin_col):
            score=next(r for r in summary['reliability'] if r['bin']==i and r['stage']==stage)
            # Keep parents without members in this bin so resampling reflects the full test partition.
            all_parents=sorted(rows.parent.unique())
            cluster=g.assign(exact=g[loss].eq(0)).groupby('parent').exact.agg(['sum','size']).reindex(all_parents).fillna(0).to_numpy()
            sample=cluster[np.random.default_rng(2026).integers(0,len(cluster),(2000,len(cluster)))].sum(axis=1)
            keep=sample[:,1]>0;lo,hi=np.quantile(sample[keep,0]/sample[keep,1],[.025,.975])
            y=score['exact']/score['held_out']
            bx.errorbar(i+1+offset,100*y,yerr=[[100*max(y-lo,0)],[100*max(hi-y,0)]],color=color,
                        fmt=mark,label=stage if i==0 else None,capsize=2)
            chart.append(dict(panel='Reliability',stage=stage,quartile=i+1,samples=score['held_out'],exact=score['exact'],
                              dev_probability=score['predicted'],low=lo,high=hi))
    dev=sorted([r for r in summary['reliability'] if r['stage']=='Raw'],key=lambda r:r['bin'])
    bx.plot([r['bin']+1 for r in dev],[100*r['predicted'] for r in dev],ls=':',color='#5f6471',lw=1.2,label='Development estimate')
    bx.set(xticks=[1,2,3,4],xlabel='Development confidence quartile',ylabel='Exact transcripts (%)')
    bx.set_ylim(-3,100);bx.grid(axis='y',alpha=.15);bx.legend(frameon=False,fontsize=6.4)
    save(fig,'spatialnet_live_confidence_damage','Real two-pass LibriCSS ASR with oracle utterance boundaries. Original Kaldi sentence margins selected 13 of 54 source-disjoint utterances for seven-channel, 100-update SpatialNet reprocessing. The left panel contains all triggered utterances. The right compares exact utterance fractions on the complete cohort with development-only four-bin estimates, with intervals resampling nine parent sessions. A gap measures competing paths within that stream, and the one-path native sentinel can give an empty transcript a large margin.',pd.DataFrame(chart))
    info=dict(triggered=len(selected),worse=int((selected.delta>0).sum()),improved=int((selected.delta<0).sum()),
              tied=int((selected.delta==0).sum()),empty_selected=int(selected['empty'].sum()),single_path_over_1e9=int((selected.selected_margin>1e9).sum()),
              harmful_empty_errors=int(selected.loc[selected['empty'],'delta'].clip(lower=0).sum()),
              frozen_scores=digest(source),plot_sha256=digest(__file__))
    (ROOT/'damage_mechanism.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':main()
