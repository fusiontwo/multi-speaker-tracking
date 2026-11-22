"""Exploratory condition ledger from immutable completed held-out predictions.

These additional descriptive strata are post hoc, not pre-registered hypotheses.
No threshold, checkpoint, prediction or benchmark score is changed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest,read_jsonl,write_jsonl
from experiments.spatial_channel_uncertainty import paired_rates


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--tag',choices=['pair','triple'],required=True)
    args=parser.parse_args()
    root=Path('results/metrics/beyond_der_local')
    comparison=root/('analysis_'+args.tag)/'summary.json'
    profiles=json.loads(comparison.read_text())['profiles']
    sources={str(comparison):digest(comparison)};rows=[];support=[]
    errors=['utterance_level_miss','overlap_induced_miss','speaker_confusion']
    bins=dict(utterance_duration=[0,.5,1,2,5,10,None],overlap_duration=[-1e-12,0,.5,1,2,5,None],
              reappearance_gap=[-1e-12,0,2,10,30,120,None],insertion_time=[0,10,30,60,120,300,None])
    for profile in profiles:
        for dataset in ['notsofar','libricss']:
            folder=root/profile/dataset;done=json.loads((folder/'completion.json').read_text())
            path=folder/'utterances.jsonl'
            assert done['utterances_sha256']==digest(path)
            sources[str(path)]=digest(path)
            data=pd.DataFrame(read_jsonl(path));assert data.prediction_status.eq('scored').all()
            assert not data.duplicated(['session','utterance_id']).any()
            parents=sorted(data.leakage_group.unique())
            groups=[('total_speaker_count',data,data.total_speaker_count),
                    ('maximum_concurrent_speakers',data,data.concurrent_speaker_count),
                    ('first_appearance',data,data.first_appearance)]
            for condition,column in [('utterance_duration','duration'),('overlap_duration','overlap_duration'),
                                     ('reappearance_gap','reappearance_gap'),('insertion_time','start')]:
                subset=data[data.first_appearance] if condition=='insertion_time' else data[~data.first_appearance] if condition=='reappearance_gap' else data
                edges=[np.inf if x is None else x for x in bins[condition]]
                groups.append((condition,subset,pd.cut(subset[column],edges,include_lowest=True)))
            for condition,subset,labels in groups:
                selected=0
                for label,group in subset.groupby(labels,observed=True):
                    grouped=group.assign(utterances=1).groupby('leakage_group')[errors+['utterances']].sum().reindex(parents,fill_value=0)
                    result=paired_rates(grouped[errors],grouped.utterances)
                    rows.append(dict(dataset=dataset,profile=profile,condition=condition,bin=str(label),
                        utterances=len(group),contributing_parent_clusters=group.leakage_group.nunique(),
                        bootstrap_parent_population=len(parents),fields=errors,rates=result,
                        ASR_error=None,spatial_condition=None,acoustic_condition=None))
                    selected+=len(group)
                assert selected==len(subset),(condition,selected,len(subset))
                support.append(dict(dataset=dataset,profile=profile,condition=condition,eligible_utterances=selected))
    out=Path('results/failure_analysis')/('beyond_der_local_'+args.tag);out.mkdir(exist_ok=True)
    write_jsonl(out/'condition_records.jsonl',rows)
    table=[]
    for row in rows:
        for i,error in enumerate(errors):
            result=row['rates']
            table.append({k:row[k] for k in ['dataset','profile','condition','bin','utterances','contributing_parent_clusters','bootstrap_parent_population']}|
                dict(error=error,rate=result['value'][i],ci_low=result['ci_low'][i] if result['ci_low'] else None,
                     ci_high=result['ci_high'][i] if result['ci_high'] else None))
    pd.DataFrame(table).to_csv(out/'conditions.csv',index=False)
    result=dict(status='completed_posthoc_condition_aggregation',profiles=profiles,rows=len(rows),support=support,
        frozen_error_definitions='Same existing 5% mapped-coverage miss rule and session-global assignment; overlap miss requires deficient stream count; confusion requires sufficient streams with wrong identity.',
        exploratory_bins=bins,selection_timing='Additional strata defined after the initial completed Test comparison; exploratory associations only.',
        unavailable=['Per-utterance ASR correctness','Source azimuth/distance/motion','SNR/reverberation labels'],
        limitations=['Error flags are distinct but need not be mutually exclusive within a whole utterance.',
            'First appearance is first annotated utterance inside the scored session, not physical entry into the room.',
            'Reappearance gap measures time since the preceding annotated utterance; no speaker motion is inferred.',
            'No causal or multiple-comparison significance claim; one training seed and no original80khpretraining.'],
        original_paper_reproduction=False,source_hashes=sources,generator_sha256=digest(__file__))
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(output=str(out),condition_rows=len(rows),table_rows=len(table))))


if __name__=='__main__':main()
