"""Exploratory calibration of saved speaker-existence probabilities only.

No new inference, confidence threshold tuning or recovery-policy fitting.
Speaker-count rank targets are not lexical or source-separation correctness.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest,read_jsonl,write_jsonl
from experiments.beyond_der_local_analysis import COLORS,LABELS,MARKERS
from experiments.figures import plt,save
from experiments.spatial_channel_uncertainty import paired_rates


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--tag',choices=['pair','triple'],required=True)
    args=parser.parse_args()
    root=Path('results/metrics/beyond_der_local');source=root/('analysis_'+args.tag)/'summary.json'
    profiles=json.loads(source.read_text())['profiles'];sources={str(source):digest(source)}
    records=[];summaries=[];bins=[]
    for dataset in ['notsofar','libricss']:
        for profile in profiles:
            folder=root/profile/dataset;done=json.loads((folder/'completion.json').read_text())
            for name in ['metrics','predictions']:
                path=folder/(name+'.jsonl');assert digest(path)==done[name+'_sha256'];sources[str(path)]=digest(path)
            metrics={r['session']:r for r in read_jsonl(folder/'metrics.jsonl')}
            predictions=read_jsonl(folder/'predictions.jsonl');assert len(metrics)==len(predictions)
            local=[]
            for pred in predictions:
                metric=metrics[pred['session']];prob=np.asarray(pred['existence_probabilities'])
                assert prob.shape==(9,) and np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
                assert 0<metric['reference_count']<=8
                stop=np.flatnonzero(prob<=.5)
                assert pred['estimated_count']==(int(stop[0]) if len(stop) else 9)
                for index,value in enumerate(prob):
                    target=int(index<metric['reference_count'])
                    local.append(dict(dataset=dataset,profile=profile,session=pred['session'],leakage_group=metric['leakage_group'],
                        query_rank=index+1,probability=float(value),target=target,squared_error=float((value-target)**2),
                        bin=min(9,int(value*10))))
            records+=local;frame=pd.DataFrame(local);parents=sorted(frame.leakage_group.unique())
            grouped=frame.assign(events=1).groupby('leakage_group')[['squared_error','events']].sum()
            brier=paired_rates(grouped[['squared_error']],grouped.events)
            ece=0.
            for interval,g in frame.groupby('bin'):
                counts=g.assign(events=1).groupby('leakage_group')[['target','probability','events']].sum().reindex(parents,fill_value=0)
                rate=paired_rates(counts[['target']],counts.events)
                confidence=float(g.probability.mean());frequency=float(g.target.mean())
                ece+=len(g)/len(frame)*abs(confidence-frequency)
                bins.append(dict(dataset=dataset,profile=profile,bin=int(interval),bin_low=interval/10,bin_high=(interval+1)/10,
                    events=len(g),recordings=g.session.nunique(),parents=g.leakage_group.nunique(),confidence=confidence,
                    observed_frequency=frequency,ci_low=rate['ci_low'][0] if rate['ci_low'] else None,
                    ci_high=rate['ci_high'][0] if rate['ci_high'] else None))
            summaries.append(dict(dataset=dataset,profile=profile,recordings=len(predictions),query_events=len(frame),
                independent_parent_clusters=len(parents),Brier=brier,ECE_equal_width_10_bins=ece))
    out=root/('calibration_'+args.tag);out.mkdir(exist_ok=True)
    write_jsonl(out/'query_records.jsonl',records)
    pd.DataFrame(bins).to_csv(out/'reliability_bins.csv',index=False)
    result=dict(status='completed_saved_probability_diagnostic',profiles=profiles,summary=summaries,
        scope='Ordered existence-query count targets only; not calibrated utterance recovery, identity correctness or ASR confidence.',
        targets='Rank k has target1 iff reference count >= k; ninth query is the stop slot; reference count used only in post-hoc grading.',
        original_paper_reproduction=False,thresholds_changed=False,analysis_timing='Exploratory after Test outputs; equal-width10bins; no threshold/policy selected.',
        uncertainty='2000 parent-cluster draws; all nine correlated queries stay within their recording and parent; marginal bin-frequency intervals; one training seed.',
        limitations=['ECE depends on binning and is descriptive here; no ECE interval or multiplicity guarantee.',
            'LibriCSS reference count is always8; calibration cannot establish count generalization.',
            'Original80khpretraining absent; local reconstruction/batch choices and checkpoint averaging are confounds.',
            'Alpha2 has additional alpha1 warm-start training; no equal-total-training-compute claim.'],
        source_hashes=sources,generator_sha256=digest(__file__))
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.9),sharex=True,sharey=True)
    for ax,dataset in zip(axes,['notsofar','libricss']):
        ax.plot([0,1],[0,1],color='#8A8F96',linestyle='--',linewidth=.9,label='Calibrated')
        for profile in profiles:
            rows=[r for r in bins if r['dataset']==dataset and r['profile']==profile]
            for i,row in enumerate(rows):
                low=row['ci_low'] if row['ci_low'] is not None else row['observed_frequency']
                high=row['ci_high'] if row['ci_high'] is not None else row['observed_frequency']
                ax.errorbar(row['confidence'],row['observed_frequency'],
                    yerr=[[max(0,row['observed_frequency']-low)],[max(0,high-row['observed_frequency'])]],
                    fmt=MARKERS[profile],color=COLORS[profile],capsize=2,ms=4,lw=1,label=LABELS[profile] if i==0 else None)
        ax.set(title=dataset.upper(),xlabel='Mean speaker-existence probability',xlim=(-.04,1.04),ylim=(-.04,1.04))
        ax.grid(alpha=.15)
    axes[0].set_ylabel('Observed existence frequency')
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=len(profiles)+1,fontsize=7,frameon=False)
    fig.tight_layout(rect=(0,0,1,.90))
    save(fig,'beyond_der_local_'+args.tag+'_calibration',
        'Post-hoc reliability of saved ordered speaker-existence probabilities from the locally trained EEND-TA models. Each recording supplies nine queries, including the stop slot. Labels indicate whether the reference speaker count reaches that query rank; no reference counts entered inference. Points show ten equal-width probability bins and 95% parent-cluster intervals on observed frequency, preserving within-recording query dependence. Empty bins are omitted; counts are in the CSV. No thresholds were retuned. LibriCSS always has eight reference speakers. This diagnostic does not calibrate lexical recovery or reproduce the original 80,000-hour-pretrained model.',pd.DataFrame(bins))
    print(json.dumps(dict(output=str(out),query_records=len(records),summary=summaries)))


if __name__=='__main__':main()
