"""GT audit of all actual Eq10--13 candidate priors; these are not clean labels."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluation.io import read_jsonl,write_jsonl,digest
from baselines.mca_dcf_ds.session_nsd import binary_segments
from experiments.adaptation_prior_analysis import prior_quality,overlap_quality
from experiments.spatial_channel_uncertainty import paired_rates
from experiments.figures import plt,save


def main():
    root=Path('results/metrics/adaptation_full_cohort')
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'}
    quality=[];overlap=[];sources={};costs=[]
    for split,count in [('dev',6),('test',54)]:
        assert json.loads((root/split/'completion.json').read_text())['recordings']==count
        metrics=read_jsonl(f'results/metrics/espnet_libricss_sc_{split}/evaluation/metrics.jsonl')
        for i,m in enumerate(metrics):
            folder=root/split/f'{i:03d}';s=sessions[m['session']]
            summary=json.loads((folder/'summary.json').read_text());assert summary['session']==s['session']
            sources[str(folder/'summary.json')]=digest(folder/'summary.json')
            arrays=np.load(folder/'priors.npz');bounds=arrays['boundaries_samples']/16000
            detected=binary_segments(arrays['nsd_overlap'][None],['overlap'],bounds)
            overlap.append(dict(split=split,session=s['session'],leakage_group=s['leakage_group'],
                **overlap_quality(s['utterances'],[[u['start'],u['end']] for u in detected],m['scored_uem'])))
            for stage in ['frequency_mean','clean_prior']:
                pred=read_jsonl(folder/f'{stage}_predictions.jsonl')[0]
                quality.append(dict(split=split,session=s['session'],leakage_group=s['leakage_group'],stage=stage,
                    segments=len(pred['segments']),**prior_quality(s['utterances'],pred['segments'],m['scored_uem'],m['mapping'])))
            costs.append(dict(split=split,session=s['session'],seconds=summary['runtime_seconds']))
    write_jsonl(root/'prior_quality.jsonl',quality);write_jsonl(root/'overlap_detection.jsonl',overlap)
    frame=pd.DataFrame(quality);ov=pd.DataFrame(overlap);aggregate=[]
    categories=['correct_solo','target_present_overlap','wrong_identity','silence']
    for split in ['dev','test']:
        g=frame[frame.split==split];og=ov[ov.split==split];ogp=og.groupby('leakage_group').sum(numeric_only=True)
        stages=[]
        for stage in ['frequency_mean','clean_prior']:
            data=g[g.stage==stage];parents=data.groupby('leakage_group').sum(numeric_only=True)
            stages.append(dict(stage=stage,segments=int(data.segments.sum()),
                **{k:float(data[k].sum()) for k in categories+['total_speaker_seconds']},
                solo_precision=paired_rates(parents[['correct_solo']],parents.total_speaker_seconds)))
        aggregate.append(dict(split=split,recordings=len(og),parents=len(ogp),stages=stages,
            overlap_precision=paired_rates(ogp[['true_positive_seconds']],ogp.predicted_overlap_seconds),
            overlap_recall=paired_rates(ogp[['true_positive_seconds']],ogp.reference_overlap_seconds),
            true_positive_seconds=float(og.true_positive_seconds.sum()),
            false_positive_seconds=float(og.false_positive_seconds.sum()),
            false_negative_seconds=float(og.false_negative_seconds.sum()),
            additional_assembly_seconds=sum(c['seconds'] for c in costs if c['split']==split)))
    result=dict(status='completed_full_cohort_candidate_prior_quality_audit',recordings=60,quality_rows=120,
        aggregate=aggregate,source_hashes=sources,analysis_sha256=digest(__file__),
        full_adaptation_or_KD_training=False,
        limits=['Qualified SC-checkpoint NSD and author cACGMM components, not full SI-SSD or MCA.',
            'Candidate non-overlap activity is an adaptation input; it is not a clean waveform or GT label.',
            'Original identity assignment fixed for all quality categories; silence/wrong-ID/overlap separated.',
            'Thresholds and alignment unchanged from prior two-dev diagnostic; no tuning on full test.'])
    (root/'summary.json').write_text(json.dumps(result,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.8));table=[]
    colors=['#0072B2','#E69F00','#D55E00','#888888'];labels=['Correct solo','Target + overlap','Wrong ID','Silence']
    for ax,split in zip(axes,['dev','test']):
        selected=next(a for a in aggregate if a['split']==split)
        for j,stage in enumerate(selected['stages']):
            bottom=0
            for category,color,label in zip(categories,colors,labels):
                value=100*stage[category]/stage['total_speaker_seconds']
                ax.bar(j,value,bottom=bottom,width=.6,color=color,label=label if j==0 else None)
                bottom+=value;table.append(dict(split=split,stage=stage['stage'],category=category,speaker_seconds=stage[category],percentage=value))
            ax.text(j,103,f"{stage['total_speaker_seconds']/60:.1f} min",ha='center',fontsize=8)
        ax.set(title=f'{split.capitalize()} · {selected["recordings"]} recordings',xticks=[0,1],xticklabels=['Frequency mean','NSD overlap removed'],ylim=(0,118),ylabel='Candidate speaker-time composition (%)');ax.grid(axis='y',alpha=.15)
    axes[1].legend(frameon=False,ncol=2,fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.17));fig.tight_layout()
    save(fig,'adaptation_full_prior_quality','Candidate-prior composition on every LibriCSS recording, using unchanged Eq10–13 threshold/alignment settings and actual frequency means retained from original cACGMM masks. The estimated NSD overlap detector is the SC-checkpoint branch with a qualified four-slot adapter, not verified independent RTM. Correct-solo, target-present overlap, wrong identity and silence are disjoint GT-audit categories with initial session IDs frozen. Labels above bars give total candidate speaker-minutes; filtering can improve purity while discarding useful solo time. These candidates are not clean waveforms, completed adaptation or KD training.',pd.DataFrame(table))
    print(json.dumps({k:v for k,v in result.items() if k!='source_hashes'},indent=2))


if __name__=='__main__':main()
