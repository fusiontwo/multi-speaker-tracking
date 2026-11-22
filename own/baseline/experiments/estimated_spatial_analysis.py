"""Activity recovery/damage from actual SC initialization, two dev conditions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluation.io import read_jsonl,write_jsonl
from evaluation.records import attach_prediction
from experiments.figures import plt,save


def main():
    root=Path('results/metrics/mca_estimated_spatial_dev')
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'}
    before={s['session']:s for s in read_jsonl('results/metrics/espnet_libricss_sc_dev/evaluation/metrics.jsonl')}
    br={r['utterance_id']:r for r in read_jsonl('results/metrics/espnet_libricss_sc_dev/evaluation/utterances.jsonl')}
    after=read_jsonl(root/'evaluation/metrics.jsonl');pred=read_jsonl(root/'predictions.jsonl')
    costs={r['session']:r for r in read_jsonl(root/'costs.jsonl')}
    records=[];comparison=[];metrics=[]
    assert len(after)==len(pred)==2
    for m,p in zip(after,pred):
        name=m['session'];old=before[name]
        # Freeze the pre-refinement identity mapping for recovery attribution.
        # Reoptimizing it after processing could conceal identity damage.
        fixed=dict(m,mapping=old['mapping'])
        rows=attach_prediction(sessions[name],'array',p['baseline'],p['segments'],fixed,.05)
        recovered=damaged=still_missed=0
        for r in rows:
            previous=br[r['utterance_id']];initial=previous['mapped_activity_recall'];new=r['mapped_activity_recall']
            recovery=initial<.05 and new>=.5
            damage=initial>=.5 and new<.5
            recovered+=int(recovery);damaged+=int(damage);still_missed+=int(initial<.05 and not recovery)
            r.update(initial_mapped_activity_recall=initial,recovery_success=bool(recovery),
                     damaged_previous_activity=bool(damage),initial_miss=bool(initial<.05),
                     recovery_action='SC_prior_plus_author_WPE_cACGMM_VAD',channel_subset=list(range(7)),
                     recovery_identity_mapping='Frozen initial session-global mapping; no rematching',
                     false_recovery=None,asr_error=None,compute_cost=None,
                     runtime=costs[name]['additional_wall_seconds'],runtime_scope='Whole session; not additive over utterances')
            records.append(r)
        comparison.append(dict(session=name,condition='0L' if 'sil2.9' in name else 'OV40',
            utterances=len(rows),initial_misses=sum(br[r['utterance_id']]['utterance_level_miss'] for r in rows),
            recovered_activity=recovered,damaged_previous_activity=damaged,unrecovered_initial_misses=still_missed,
            before_DER=old['DER'],after_DER=m['DER'],
            before_false_alarm_seconds=old['false_alarm_seconds'],after_false_alarm_seconds=m['false_alarm_seconds'],
            mapping_changed=old['mapping']!=m['mapping'],cost=costs[name]))
        for stage,x in [('SC',old),('SC + spatial',m)]:
            metrics.append(dict(condition=comparison[-1]['condition'],stage=stage,DER=x['DER'],MI=x['MI'],FA=x['FA'],CF=x['CF']))
    write_jsonl('results/failure_analysis/estimated_spatial_recovery.jsonl',records)
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.7),gridspec_kw={'width_ratios':[1.3,1]})
    positions=np.array([0,1,2.8,3.8]);bottom=np.zeros(4)
    for field,color,label in [('MI','#D55E00','Miss'),('CF','#0072B2','Confusion'),('FA','#009E73','False alarm')]:
        values=np.array([m[field] for m in metrics])*100
        axes[0].bar(positions,values,bottom=bottom,width=.65,color=color,label=label,edgecolor='white',linewidth=.4);bottom+=values
    axes[0].set(xticks=positions,xticklabels=['0L\nSC','0L\n+ spatial','OV40\nSC','OV40\n+ spatial'],ylabel='Diarization error (%)')
    axes[0].legend(frameon=False,ncol=3,fontsize=7);axes[0].margins(y=.2)
    for i,c in enumerate(comparison):
        axes[1].bar(i-.18,c['recovered_activity'],width=.34,color='#009E73',label='Recovered miss' if i==0 else None)
        axes[1].bar(i+.18,c['damaged_previous_activity'],width=.34,color='#D55E00',label='Damaged activity' if i==0 else None)
    axes[1].set(xticks=[0,1],xticklabels=['0L','OV40'],ylabel='Utterances (count)')
    axes[1].legend(frameon=False,fontsize=7);axes[1].margins(y=.25)
    for ax in axes:ax.grid(axis='y',alpha=.17)
    fig.tight_layout()
    save(fig,'estimated_spatial_recovery_damage','Estimated SC priors followed by the original author WPE/cACGMM and MATLAB VAD component on the predeclared 0L and OV40 development recordings. Left: zero-collar, overlap-including DER with independently optimal session-global mappings. Right: activity recovery and damage with the initial mapping frozen: recovered means initial mapped recall <5% and refined recall >=50%; damage means initial recall >=50% and refined recall <50%. These thresholds come from the existing evaluation protocol. No GT activity is supplied to inference; seven original channels are used for spatial refinement. Both recordings share one parent session, so no population confidence interval is shown. This is predecessor VAD, not MCA Eq.10, full SI-SSD, lexical recovery or acoustic-artifact validation.',pd.DataFrame(metrics))
    summary=dict(status='completed_estimated_prior_spatial_component_diagnostic',comparisons=comparison,
        total_utterance_records=len(records),independent_parents=1,CI=None,
        identity_assignment='Optimal per-stage DER; frozen initial mapping for per-utterance recovery/damage',
        limitations=['Two selected dev conditions, one parent; no generalization inference',
            'Inherited SC speaker slots cannot create an undiscovered identity',
            'Activity coverage does not establish correct words or acoustically correct separation',
            'False alarm speaker-time is measured; false lexical/acoustic recovery labels are unavailable',
            'Original predecessor MATLAB VAD differs from MCA frequency-mean posterior Eq.10',
            'Additional cost includes GPU startup and posterior IO; no ASR/FLOPs/device-wide peak measurement'])
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
