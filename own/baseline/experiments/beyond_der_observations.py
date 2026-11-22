"""Post-hoc paired evidence; does not alter models, thresholds or predictions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest
from experiments.spatial_channel_uncertainty import paired_rates


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',choices=['pair','triple'],required=True)
    args=parser.parse_args()
    root=Path('results/metrics/beyond_der_local')/('analysis_'+args.tag)
    summary=json.loads((root/'summary.json').read_text())
    metrics=pd.read_csv(root/'session_metrics.csv')
    profiles=summary['profiles']
    checks=[]
    for dataset in metrics.dataset.unique():
        frame=metrics[metrics.dataset==dataset].copy()
        frame['error_seconds']=frame[['miss_seconds','false_alarm_seconds','confusion_seconds']].sum(axis=1)
        reference=frame[frame.profile=='baseline'].set_index('session').sort_index()
        for profile in profiles[1:]:
            action=frame[frame.profile==profile].set_index('session').reindex(reference.index)
            assert not action.isna().all(axis=1).any()
            assert (reference.leakage_group==action.leakage_group).all()
            # The scorer partitions the same reference at each system's distinct
            # hypothesis boundaries, introducing tiny float64 summation error.
            denominator_error=float(np.max(np.abs(reference.reference_speaker_seconds-action.reference_speaker_seconds)))
            np.testing.assert_allclose(reference.reference_speaker_seconds,action.reference_speaker_seconds,rtol=0,atol=1e-8)
            np.testing.assert_array_equal(reference.reference_count,action.reference_count)
            fields=['error_seconds','miss_seconds','false_alarm_seconds','confusion_seconds']
            difference=action[fields]-reference[fields]
            difference['leakage_group']=reference.leakage_group
            difference['reference_speaker_seconds']=reference.reference_speaker_seconds
            difference['count_error']=action.first_stop_count_absolute_error-reference.first_stop_count_absolute_error
            difference['recordings']=1
            grouped=difference.groupby('leakage_group').sum(numeric_only=True)
            checks.append(dict(dataset=dataset,comparison=profile+' minus baseline',sessions=len(reference),
                independent_clusters=len(grouped),reference_duration_roundoff_seconds=denominator_error,
                DER_MI_FA_CF_difference=paired_rates(grouped[fields],grouped.reference_speaker_seconds),
                count_MAE_difference=paired_rates(grouped[['count_error']],grouped.recordings),
                interpretation='Negative DER difference is favorable; positive count-MAE difference is unfavorable.'))
    distributions=[]
    for (dataset,profile,reference_count,estimated_count),frame in metrics.groupby(
            ['dataset','profile','reference_count','estimated_count']):
        distributions.append(dict(dataset=dataset,profile=profile,reference_count=int(reference_count),
            estimated_count=int(estimated_count),recordings=len(frame)))
    data=dict(status='measured_local_protocol_observations',original_paper_reproduction=False,
        profiles=profiles,paired_comparisons=checks,count_distributions=distributions,
        uncertainty='2,000 paired parent-cluster bootstrap draws, seed 2026; marginal intervals without multiplicity correction; one training seed.',
        observation=dict(
            research_question='Does a lower diarization error necessarily imply better speaker counting?',
            experimental_setup='Full-size EEND-TA; identical local train/dev cohorts, seed and baseline/alpha1 stage budgets; frozen averaged checkpoints and Test thresholds.',
            quantitative_evidence='paired_comparisons and count_distributions; all completed 129 NOTSOFAR and 54 LibriCSS recordings per objective.',
            supporting_figures=['beyond_der_local_'+args.tag+'_performance','beyond_der_local_'+args.tag+'_counting'],
            interpretation='Use paired comparisons to distinguish time-weighted DER changes from recording-level count error. A mismatch is specific to this local protocol.',
            existing_method_limitation='A DER-only selection criterion does not directly constrain speaker-count error; this experiment does not establish inferiority of the original pretrained method.',
            system_design_hypothesis='Evaluate missed identities, count calibration and confusion jointly before choosing a recovery trigger or objective.',
            limitations=['Original 80,000-hour pretraining absent; reconstructed frontend and per-recording BatchNorm are confounds.',
                'Dev-only analysis shows checkpoint averaging degradation; its mechanism is unresolved.',
                'Alpha2 includes an additional alpha1 stage and is not an equal-total-compute comparison.',
                'LibriCSS has only nine independent parents and eight reference speakers throughout.',
                'No source separation, lexical recovery, causality or scheduler novelty follows from these metrics.']),
        source_hashes={str(p):digest(p) for p in [root/'summary.json',root/'session_metrics.csv']},
        generator_sha256=digest(__file__))
    path=Path('results/observations')/('beyond_der_local_'+args.tag+'.json')
    path.write_text(json.dumps(data,indent=2)+'\n')
    pd.DataFrame(distributions).to_csv(Path('results/tables')/('beyond_der_local_'+args.tag+'_count_distribution.csv'),index=False)
    print(json.dumps(dict(output=str(path),comparisons=len(checks))))


if __name__=='__main__':main()
