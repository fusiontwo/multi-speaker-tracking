"""Figures/statistics for the nominal-geometry learned-feature diagnostic."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluation.metrics import cluster_bootstrap
from experiments.figures import plt,save


def main():
    d=pd.read_json('results/metrics/phasecoder_probe/predictions.jsonl',lines=True)
    p=d.pivot(index=['session','utterance_id'],columns='feature',values='correct')
    if len(p)!=539 or p.isna().any().any():raise ValueError('Incomplete common cohort')
    features=['magnitude','IPD','ILD','SCM','PhaseCoder'];rows=[]
    for feature in features:
        g=d[d.feature==feature]
        rows.append(dict(feature=feature,**cluster_bootstrap(g.to_dict('records'),'correct')))
    summary=pd.DataFrame(rows)
    difference=cluster_bootstrap([dict(session=index[0],difference=float(row.PhaseCoder)-float(row.IPD))
                                 for index,row in p.iterrows()],'difference')
    unique_phase=int((p.PhaseCoder&~p.IPD).sum());unique_ipd=int((p.IPD&~p.PhaseCoder).sum())
    meta=dict(status='measured_cross_task_nominal_geometry_probe',utterances=len(p),sessions=p.index.get_level_values('session').nunique(),
        features=rows,paired_PhaseCoder_minus_IPD=difference,phase_only_vs_IPD=unique_phase,IPD_only_vs_phase=unique_ipd,
        union_phase_IPD=int((p.PhaseCoder|p.IPD).sum()),geometry='official nominal coordinates; source TODO unresolved',
        original_localization_task=False,doa_accuracy=None,confidence_interval='2000 session bootstrap replicates, seed 2026; only 6 clusters, exploratory')
    Path('results/metrics/phasecoder_probe/summary.json').write_text(json.dumps(meta,indent=2))
    by=d.groupby(['session','feature']).correct.mean().unstack()
    fig,axes=plt.subplots(1,2,figsize=(7.05,3.0),gridspec_kw={'width_ratios':[1.4,1]})
    x=np.arange(len(features));colors=['#999999','#0072B2','#009E73','#CC79A7','#D55E00']
    low=100*(summary['mean']-summary.ci_low);hi=100*(summary.ci_high-summary['mean'])
    axes[0].bar(x,100*summary['mean'],color=colors,width=.62,zorder=2)
    axes[0].errorbar(x,100*summary['mean'],yerr=np.stack([low,hi]),fmt='none',ecolor='#243746',capsize=2,lw=.85,zorder=3)
    axes[0].set(xticks=x,xticklabels=['Magnitude','IPD','ILD','SCM','PhaseCoder'],ylabel='Oracle-enrolled identity accuracy (%)',ylim=(0,85))
    axes[0].tick_params(axis='x',labelsize=7);axes[0].grid(axis='y',alpha=.18,zorder=0)
    for i,(_,row) in enumerate(by.iterrows()):
        axes[1].plot([0,1],100*row[['IPD','PhaseCoder']],color='#AAB7BF',lw=.8,zorder=1)
        axes[1].scatter([0,1],100*row[['IPD','PhaseCoder']],color=['#0072B2','#D55E00'],s=24,zorder=2)
    axes[1].set(xticks=[0,1],xticklabels=['IPD','PhaseCoder'],xlim=(-.3,1.3),ylim=(0,85),ylabel='Per-session identity accuracy (%)')
    axes[1].grid(axis='y',alpha=.18);fig.tight_layout()
    caption=('Controlled spatial-feature diagnostic on 539 held-out-half utterances from 6 NOTSOFAR development sessions. '
      'All descriptors use identical seven-channel samples retained as complete 250 ms snippets (at most 2 s per utterance). '
      'PhaseCoder uses the unchanged official checkpoint and published nominal NOTSOFAR microphone coordinates; the source geometry retains an unresolved TODO. '
      'Its 256-dimensional snippet embeddings are mean-pooled and classified against first-half solo-speech speaker prototypes. '
      'Left: pooled accuracy and 95% session-bootstrap intervals (2000 replicates, 6 clusters). Right: paired session accuracies. '
      'This is an oracle-enrollment identity probe, not localization accuracy or a trained diarizer ablation. No source DOA is fabricated.')
    save(fig,'phasecoder_nominal_geometry_probe',caption,summary)
    by.to_csv('results/tables/phasecoder_probe_sessions.csv')
    print(json.dumps(meta,indent=2))


if __name__=='__main__':main()
