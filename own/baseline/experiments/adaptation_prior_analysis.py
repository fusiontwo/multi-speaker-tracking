"""Measured Eq10--13 prior purity; GT is used only after inference for audit."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation.io import read_jsonl, write_jsonl, digest
from evaluation.intervals import by_speaker, activity_segments, duration, intersect
from evaluation.records import attach_prediction
from baselines.mca_dcf_ds.session_nsd import binary_segments
from experiments.figures import plt, save


def prior_quality(reference, hypothesis, uem, mapping):
    """Disjoint speaker-time categories, with the INITIAL SC mapping frozen."""
    refs=by_speaker(reference,uem);hyps=by_speaker(hypothesis,uem)
    pieces=activity_segments({'r:'+k:v for k,v in refs.items()}|{'h:'+k:v for k,v in hyps.items()},uem)
    totals=dict(correct_solo=0.,target_present_overlap=0.,wrong_identity=0.,silence=0.)
    for a,b,active in pieces:
        rs={x[2:] for x in active if x.startswith('r:')}
        hs={x[2:] for x in active if x.startswith('h:')}
        for h in hs:
            target=mapping.get(h)
            category=('silence' if not rs else 'wrong_identity' if target not in rs
                      else 'correct_solo' if len(rs)==1 else 'target_present_overlap')
            totals[category]+=b-a
    total=sum(totals.values())
    return dict(**totals,total_speaker_seconds=total,
                solo_precision=totals['correct_solo']/total if total else None)


def overlap_quality(reference, detected, uem):
    true_intervals=[[a,b] for a,b,active in activity_segments(by_speaker(reference,uem),uem) if len(active)>1]
    detection=intersect(detected,uem)
    tp=duration(intersect(true_intervals,detection));gt=duration(true_intervals);est=duration(detection)
    return dict(true_positive_seconds=tp,false_positive_seconds=est-tp,false_negative_seconds=gt-tp,
                reference_overlap_seconds=gt,predicted_overlap_seconds=est,
                precision=tp/est if est else None,recall=tp/gt if gt else None)


def main():
    root=Path('results/metrics/mca_estimated_nsd_dev')
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'}
    initial={m['session']:m for m in read_jsonl('results/metrics/espnet_libricss_sc_dev/evaluation/metrics.jsonl')}
    initial_rows={r['utterance_id']:r for r in read_jsonl('results/metrics/espnet_libricss_sc_dev/evaluation/utterances.jsonl')}
    quality=[];overlaps=[];metrics=[];records=[];candidates=[];costs=[]
    for index in [0,5]:
        folder=root/f'{index:03d}';ad=folder/'adaptation_v2'
        summary=json.loads((ad/'summary.json').read_text());name=summary['session']
        session=sessions[name];old=initial[name];mapping=old['mapping'];uem=old['scored_uem']
        condition='0L' if index==0 else 'OV40'
        arrays=np.load(ad/'priors.npz');bounds=arrays['boundaries_samples']/16000
        overlap_segments=binary_segments(arrays['nsd_overlap'][None],['overlap'],bounds)
        overlaps.append(dict(condition=condition,session=name,
            **overlap_quality(session['utterances'],[[u['start'],u['end']] for u in overlap_segments],uem)))
        for stage in ['frequency_mean','clean_prior']:
            prediction=read_jsonl(ad/f'{stage}_predictions.jsonl')[0]
            quality.append(dict(condition=condition,session=name,stage=stage,
                **prior_quality(session['utterances'],prediction['segments'],uem,mapping)))
        for stage in ['nsd','frequency_mean','clean_prior']:
            path=folder/'nsd/predictions.jsonl' if stage=='nsd' else ad/f'{stage}_predictions.jsonl'
            prediction=read_jsonl(path)[0]
            metric=next(x for x in read_jsonl(root/f'{stage}_evaluation/metrics.jsonl') if x['session']==name)
            metrics.append(dict(condition=condition,session=name,stage=stage,
                role='adaptation_input_not_diarization_output' if stage=='clean_prior' else 'qualified_component',
                **{k:metric[k] for k in ['DER','MI','FA','CF','JER']},
                mapping_changed=metric['mapping']!=mapping))
            rows=attach_prediction(session,'array',prediction['baseline'],prediction['segments'],dict(metric,mapping=mapping),.05)
            for row in rows:
                before=initial_rows[row['utterance_id']]['mapped_activity_recall'];after=row['mapped_activity_recall']
                row.update(stage=stage,initial_mapped_activity_recall=before,
                    recovery_success=bool(before<.05 and after>=.5) if stage!='clean_prior' else None,
                    damaged_previous_activity=bool(before>=.5 and after<.5) if stage!='clean_prior' else None,
                    comparison_role='adaptation_input' if stage=='clean_prior' else 'component_activity',
                    recovery_identity_mapping='frozen initial SC session mapping',
                    prediction_provenance={k:prediction.get(k) for k in ['run_id','checkpoint_sha256','conditioning','experiment_profile']},
                    channel_subset=[0] if stage=='nsd' else list(range(7)),asr_error=None,false_recovery=None,
                    compute_cost=None,runtime=prediction['runtime_seconds'],runtime_scope='whole stage, not additive per utterance')
                records.append(row)
        prior=json.loads((ad/'clean_prior.json').read_text())
        for speaker in summary['speakers']:
            spans=[u for u in prior['segments'] if u['speaker']==speaker]
            for number,span in enumerate(spans):
                # No GT is used to accept, reject or rank a training segment.
                q=prior_quality(session['utterances'],[span],uem,mapping)
                candidates.append(dict(dataset='libricss',session=name,condition=condition,speaker=speaker,
                    segment_index=number,start=span['start'],end=span['end'],duration=span['end']-span['start'],
                    annotation_audit_only=True,**q))
        nsd_summary=json.loads((folder/'nsd/summary.json').read_text())
        costs.append(dict(condition=condition,session=name,frontend_seconds=nsd_summary['frontend_seconds'],
            nsd_seconds=nsd_summary['prediction']['runtime_seconds'],nsd_model_seconds=nsd_summary['prediction']['model_seconds'],
            nsd_peak_gpu_allocated_bytes=nsd_summary['prediction']['peak_gpu_allocated_bytes'],
            prior_assembly_seconds=summary['runtime_seconds'],
            cost_scope='Additional to already measured SC + WPE/cACGMM; no ASR, FLOPs, adaptation training or device-wide peak'))
    write_jsonl('results/failure_analysis/mca_estimated_nsd_utterances.jsonl',records)
    write_jsonl('results/failure_analysis/mca_adaptation_candidate_audit.jsonl',candidates)
    df=pd.DataFrame(quality)
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.85),gridspec_kw={'width_ratios':[1.35,1]})
    colors={'correct_solo':'#0072B2','target_present_overlap':'#E69F00','wrong_identity':'#D55E00','silence':'#777777'}
    labels={'correct_solo':'Correct solo','target_present_overlap':'Target + overlap','wrong_identity':'Wrong identity','silence':'Silence'}
    positions=np.array([0,1,2.8,3.8]);bottom=np.zeros(4)
    for key,color in colors.items():
        values=df[key].to_numpy()
        axes[0].bar(positions,values,bottom=bottom,width=.65,color=color,label=labels[key],edgecolor='white',linewidth=.3)
        bottom+=values
    axes[0].set(xticks=positions,xticklabels=['0L\nEq. 10–11','0L\n+ Eq. 13','OV40\nEq. 10–11','OV40\n+ Eq. 13'],
                ylabel='Retained speaker-time (s)',ylim=(0,max(bottom)*1.2))
    axes[0].legend(frameon=False,ncol=2,fontsize=6.6,loc='upper left')
    for i,row in enumerate(overlaps):
        for offset,key,label,color in [(-.17,'precision','Precision','#0072B2'),(.17,'recall','Recall','#D55E00')]:
            value=row[key]
            if value is not None:
                axes[1].bar(i+offset,100*value,width=.3,color=color,label=label if i==1 else None)
                axes[1].text(i+offset,100*value+2,f'{100*value:.1f}',ha='center',fontsize=7)
            else:
                axes[1].text(i+offset,4,'N/A',ha='center',fontsize=7,rotation=90)
    axes[1].set(xticks=[0,1],xticklabels=['0L','OV40'],ylabel='NSD overlap detection (%)',ylim=(0,105))
    axes[1].legend(frameon=False,fontsize=7,loc='upper right')
    for ax in axes:ax.grid(axis='y',alpha=.16)
    fig.tight_layout()
    caption=('MCA adaptation-prior equations applied to measured components on two predeclared LibriCSS development recordings. '
        'Left: disjoint speaker-time categories before and after NSD overlap removal. The initial SC identity mapping is frozen. '
        'Correct solo requires the mapped reference speaker to be the only active reference. Target + overlap is contaminated '
        'adaptation audio despite a correct identity. Right: duration-weighted NSD overlap precision and recall; N/A denotes no '
        'reference overlap. NSD uses the SC DCF checkpoint branch and a qualified four-slot session adapter, not verified RTM '
        'weights. Spatial masks use original guided cACGMM; midpoint-cell timing is an explicit reconstruction choice. '
        'No GT conditions inference. One parent session precludes a population confidence interval. This is prior-quality '
        'validation, not full MCA performance or an ablation of its trained adaptation model.')
    figure_data=pd.concat([df.assign(table='prior_quality'),pd.DataFrame(overlaps).assign(table='overlap_detection')],ignore_index=True)
    save(fig,'mca_adaptation_prior_quality',caption,figure_data)
    groups=pd.DataFrame(candidates).groupby(['condition','speaker']).agg(
        segments=('duration','size'),seconds=('duration','sum'),minimum_duration=('duration','min'),median_duration=('duration','median')).reset_index()
    groups.to_csv('results/tables/mca_adaptation_candidate_inventory.csv',index=False)
    pd.DataFrame(metrics).to_csv('results/tables/mca_estimated_component_metrics.csv',index=False)
    pd.DataFrame(costs).to_csv('results/tables/mca_estimated_component_costs.csv',index=False)
    summary=dict(status='completed_qualified_Eq10_13_component_analysis',quality=quality,overlap_detection=overlaps,
        metrics=metrics,costs=costs,utterance_records=len(records),candidate_segments=len(candidates),
        independent_parent_sessions=1,confidence_interval=None,
        candidate_inventory=groups.to_dict('records'),
        hypothesis='Do not attribute these component results to published MCA: independent RTM and MC adaptation are absent',
        inference_rule_changes_after_scoring=False,
        protocol='Spatial >.2; NSD >.5; same existing miss <.05 / recovery >=.5; initial global identity map frozen',
        source_sha256=digest(__file__))
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
