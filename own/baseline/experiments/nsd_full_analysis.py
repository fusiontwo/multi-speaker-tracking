"""Full-cohort qualified NSD failure, recovery and damage; no MCA claim."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluation.io import digest, read_jsonl, write_jsonl
from evaluation.records import attach_prediction
from evaluation.activity_change import identity_activity_ledger
from evaluation.intervals import by_speaker, duration, intersect
from baselines.mca_dcf_ds.session_nsd import binary_segments
from experiments.spatial_channel_uncertainty import paired_rates
from experiments.figures import plt, save

ROOT=Path('results/metrics/nsd_full_cohort')


def main():
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'}
    records=[]; actions=[]; ledgers=[]; source_hashes={}
    for split,expected in [('dev',6),('test',54)]:
        assert json.loads((ROOT/split/'completion.json').read_text())['recordings']==expected
        initial=Path(f'results/metrics/espnet_libricss_sc_{split}')
        old_metrics={m['session']:m for m in read_jsonl(initial/'evaluation/metrics.jsonl')}
        old_predictions={m['session']:m for m in read_jsonl(initial/'predictions.jsonl')}
        old_utterances={r['utterance_id']:r for r in read_jsonl(initial/'evaluation/utterances.jsonl')}
        metrics={m['session']:m for m in read_jsonl(ROOT/split/'evaluation/metrics.jsonl')}
        for i,pred in enumerate(read_jsonl(ROOT/split/'predictions.jsonl')):
            name=pred['session'];s=sessions[name];before=old_metrics[name];after=metrics[name]
            run=json.loads((ROOT/split/f'{i:03d}/run.json').read_text())
            nsd=json.loads((ROOT/split/f'{i:03d}/nsd/summary.json').read_text())
            source_hashes[str(ROOT/split/f'{i:03d}/run.json')]=digest(ROOT/split/f'{i:03d}/run.json')
            fixed=dict(after,mapping=before['mapping'])
            rows=attach_prediction(s,'array',pred['baseline'],pred['segments'],fixed,.05)
            stitched=np.load(ROOT/split/f'{i:03d}/nsd/stitched.npz')
            counts=stitched['speaker_coverage']
            permitted=by_speaker(binary_segments(counts>0,nsd['speakers'],stitched['boundaries_seconds']),s['uem'])
            inverse_mapping={gt:hyp for hyp,gt in before['mapping'].items()}
            for r in rows:
                old=old_utterances[r['utterance_id']];a=old['mapped_activity_recall'];b=r['mapped_activity_recall']
                identity=inverse_mapping.get(r['ground_truth_speaker'])
                interval=intersect([[r['start'],r['end']]],s['uem'])
                selected=duration(intersect(interval,permitted.get(identity,[])))/duration(interval)
                r.update(action='qualified_NSD',initial_mapped_activity_recall=a,initial_miss=a<.05,
                    recovery_success=a<.05 and b>=.5,damaged_previous_activity=a>=.5 and b<.5,
                    channel_subset=[0],recovery_action='qualified_NSD',
                    recovery_identity_mapping='Initial SC session-global mapping frozen',
                    false_recovery=None,asr_error=None,compute_cost=None,runtime=run['seconds'],
                    runtime_scope='Whole-recording frontend+model command time, not additive over utterances; existing SC cost separate',
                    initial_hypothesis_identity=identity,selected_window_activity_recall=selected,
                    nsd_miss_mechanism=(None if not r['utterance_level_miss'] else
                        'no_initial_mapped_identity' if identity is None else
                        'zero_selected_window_support' if selected==0 else
                        'less_than_5pct_selected_window_support' if selected<.05 else
                        'posterior_rejection_despite_selected_support'))
                records.append(r)
            ledger=identity_activity_ledger(s['utterances'],old_predictions[name]['segments'],pred['segments'],s['uem'],before['mapping'])
            ledgers.append(dict(session=name,split=split,leakage_group=s['leakage_group'],**ledger))
            speakers={r['ground_truth_speaker']:r for r in rows}
            old_speakers={r['ground_truth_speaker']:old_utterances[r['utterance_id']] for r in rows}
            actions.append(dict(session=name,split=split,leakage_group=s['leakage_group'],profile='qualified_NSD',
                channels=1,channel_subset='0',windows=nsd['windows'],
                before_DER=before['DER'],DER=after['DER'],JER=after['JER'],
                before_error_seconds=sum(before[k] for k in ['miss_seconds','false_alarm_seconds','confusion_seconds']),
                error_seconds=sum(after[k] for k in ['miss_seconds','false_alarm_seconds','confusion_seconds']),
                reference_speaker_seconds=after['reference_speaker_seconds'],
                miss_seconds=after['miss_seconds'],false_alarm_seconds=after['false_alarm_seconds'],confusion_seconds=after['confusion_seconds'],
                before_false_alarm_seconds=before['false_alarm_seconds'],
                initial_count=before['predicted_count'],after_count=after['predicted_count'],
                mapping_changed=before['mapping']!=after['mapping'],
                initial_misses=sum(r['initial_miss'] for r in rows),
                recovered_activity=sum(r['recovery_success'] for r in rows),
                damage_utterances=sum(r['damaged_previous_activity'] for r in rows),
                exact_speaker_misses_before=sum(r['speaker_level_miss'] for r in old_speakers.values()),
                exact_speaker_misses_after_fixed_ID=sum(r['speaker_level_miss'] for r in speakers.values()),
                gained_correct_seconds=ledger['gained_correct_seconds'],lost_correct_seconds=ledger['lost_correct_seconds'],
                additional_wall_seconds=run['seconds'],model_seconds=pred['model_seconds'],
                peak_gpu_allocated_bytes=pred['peak_gpu_allocated_bytes'],
                unselected_identity_frame_fraction=float((counts==0).mean()),
                selection_scope='Zero-coverage identities are structural zeros, not inferred neural silence'))
    data=pd.DataFrame(actions); utterances=pd.DataFrame(records)
    assert len(data)==60 and len(utterances)==5023
    data.to_csv('results/tables/nsd_full_sessions.csv',index=False)
    write_jsonl('results/failure_analysis/nsd_full_utterances.jsonl',records)
    write_jsonl(ROOT/'speaker_time_ledgers.jsonl',ledgers)
    aggregate=[]
    for split,g in data.groupby('split'):
        grouped=g.groupby('leakage_group').sum(numeric_only=True)
        rates=paired_rates(grouped[['before_error_seconds','error_seconds']],grouped.reference_speaker_seconds)
        difference=paired_rates((grouped.error_seconds-grouped.before_error_seconds).to_numpy()[:,None],grouped.reference_speaker_seconds)
        aggregate.append(dict(split=split,recordings=len(g),independent_parents=len(grouped),
            DER_before_after=rates,DER_difference=difference,windows=int(g.windows.sum()),
            initial_misses=int(g.initial_misses.sum()),recovered=int(g.recovered_activity.sum()),
            damaged=int(g.damage_utterances.sum()),exact_speaker_misses_before=int(g.exact_speaker_misses_before.sum()),
            exact_speaker_misses_after_fixed_ID=int(g.exact_speaker_misses_after_fixed_ID.sum()),
            reference_speaker_seconds=float(g.reference_speaker_seconds.sum()),
            missed_speaker_seconds=float(g.miss_seconds.sum()),confusion_seconds=float(g.confusion_seconds.sum()),
            before_false_alarm_seconds=float(g.before_false_alarm_seconds.sum()),false_alarm_seconds=float(g.false_alarm_seconds.sum()),
            gained_correct_seconds=float(g.gained_correct_seconds.sum()),lost_correct_seconds=float(g.lost_correct_seconds.sum()),
            additional_seconds=float(g.additional_wall_seconds.sum()),model_seconds=float(g.model_seconds.sum()),
            peak_GPU_allocated_bytes=int(g.peak_gpu_allocated_bytes.max()),mean_JER=float(g.JER.mean())))
    other=pd.DataFrame(read_jsonl('results/failure_analysis/spatial_channel_utterances.jsonl'))
    joined=pd.concat([other[other.split=='test'],utterances[utterances.split=='test']],ignore_index=True)
    missed=joined[joined.initial_miss]
    matrix=missed.pivot(index='utterance_id',columns='action',values='recovery_success')
    profiles=['channel2','channel4','channel7','qualified_NSD'];matrix=matrix[profiles]
    assert matrix.shape==(301,4) and not matrix.isna().any().any()
    matrix.to_csv('results/recovery_oracle/nsd_spatial_success_matrix.csv')
    values=matrix.to_numpy(bool);union=values.any(1);best=int(values.sum(0).argmax())
    comp=dict(initial_misses=len(matrix),union_recovered=int(union.sum()),best_fixed=profiles[best],
        best_fixed_recovered=int(values.sum(0).max()),oracle_gap=int(union.sum()-values.sum(0).max()),
        actions=[dict(profile=p,recovered=int(values[:,i].sum()),unique=int((values[:,i]&(values.sum(1)==1)).sum())) for i,p in enumerate(profiles)])
    # Include all nine test parent groups even if a parent contributes no misses.
    parents=sorted(utterances[utterances.split=='test'].leakage_group.unique())
    ref=utterances.set_index('utterance_id').loc[matrix.index]
    grouped=pd.DataFrame(dict(parent=ref.leakage_group.to_numpy(),miss=1,union=union.astype(int),
        best=values[:,best].astype(int),gap=union.astype(int)-values[:,best].astype(int))).groupby('parent').sum().reindex(parents,fill_value=0)
    comp['paired_conditional_CI']=paired_rates(grouped[['union','best','gap']],grouped['miss'])
    # Descriptive failure strata, not threshold tuning or causal attribution.
    condition_rows=[]
    for split in ['dev','test']:
        cohort=utterances[utterances.split==split].copy()
        parent_ids=sorted(cohort.leakage_group.unique())
        strata=[('duration',pd.cut(cohort.duration,[0,.5,1,2,5,10,20,np.inf],right=True,include_lowest=True)),
            ('overlap_ratio',pd.cut(cohort.overlap_ratio,[-1e-12,0,.25,.5,.75,1.],right=True,include_lowest=True)),
            ('concurrent_speaker_count',cohort.concurrent_speaker_count.astype(str)),
            ('first_appearance',cohort.first_appearance.astype(str)),
            ('reappearance_gap',pd.cut(cohort.reappearance_gap,[0,1,5,10,30,60,np.inf],right=True,include_lowest=True))]
        for variable,bins in strata:
            for label,g in cohort.groupby(bins,observed=True):
                fields=['utterance_level_miss','speaker_confusion','overlap_induced_miss','initial_miss','recovery_success','damaged_previous_activity']
                totals=g.assign(count=1).groupby('leakage_group')[fields+['count']].sum().reindex(parent_ids,fill_value=0)
                rates=paired_rates(totals[fields[:3]],totals['count'])
                recovery=paired_rates(totals[['recovery_success']],totals.initial_miss)
                condition_rows.append(dict(split=split,variable=variable,bin=str(label),unit='utterance',
                    samples=len(g),contributing_parents=g.leakage_group.nunique(),bootstrap_parent_population=len(parent_ids),
                    miss_confusion_overlapmiss=rates,recovery_recall=recovery,
                    initial_misses=int(g.initial_miss.sum()),recovered=int(g.recovery_success.sum()),
                    damaged=int(g.damaged_previous_activity.sum())))
        speakers=cohort.drop_duplicates(['session','ground_truth_speaker']).copy()
        bins=pd.cut(speakers.speaker_total_speaking_duration,[0,10,30,60,120,np.inf],right=True,include_lowest=True)
        for label,g in speakers.groupby(bins,observed=True):
            totals=g.assign(count=1).groupby('leakage_group')[['speaker_level_miss','paper_missed_speaker','count']].sum().reindex(parent_ids,fill_value=0)
            condition_rows.append(dict(split=split,variable='speaker_total_speaking_duration',bin=str(label),unit='speaker_recording',
                samples=len(g),contributing_parents=g.leakage_group.nunique(),bootstrap_parent_population=len(parent_ids),
                exact_and_under5pct_speaker_miss=paired_rates(totals[['speaker_level_miss','paper_missed_speaker']],totals['count'])))
    write_jsonl(ROOT/'failure_conditions.jsonl',condition_rows)
    result=dict(status='completed_all_LibriCSS_qualified_NSD_component',full_MCA_reproduction=False,
        recordings=60,utterance_records=5023,total_windows=int(data.windows.sum()),
        failure_condition_rows=len(condition_rows),failure_conditions_sha256=digest(ROOT/'failure_conditions.jsonl'),
        aggregate=aggregate,complementarity=comp,
        missed_utterance_mechanisms=utterances[utterances.utterance_level_miss].groupby(['split','nsd_miss_mechanism']).size().reset_index(name='utterances').to_dict('records'),
        execution_interruption=json.loads((ROOT/'execution_interruption.json').read_text()),
        analysis_sha256=digest(__file__),source_hashes=source_hashes,
        limitations=['SC checkpoint NSD tensors are not verified independent RTM or trained MCA.',
            'Existing four-slot session combination is qualified and unchanged, not a released RTM decoder.',
            'Inherited initial identities cannot invent missing speaker slots; no oracle priors used.',
            'DER uses stage-optimal assignments; recovery/damage freezes initial identities.',
            'Activity recovery is not intelligible speech or correct transcription.',
            'SC and spatial test outputs were already inspected; this extension is exploratory.',
            'The four-action matrix contains three subsets of one statistical predecessor and one qualified neural component, not four full baselines.',
            'Measured successful inference includes frontend and model startup; FLOPs and device-wide memory unmeasured.',
            'SIGTERM-interrupted attempts are preserved and excluded from successful action timings; their wall time was not fully measured.'])
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.8));fig_data=[]
    for j,split in enumerate(['dev','test']):
        g=data[data.split==split];den=g.reference_speaker_seconds.sum()
        initial=[m for m in read_jsonl(f'results/metrics/espnet_libricss_sc_{split}/evaluation/metrics.jsonl')]
        for k,(name,records_) in enumerate([('Initial SC',initial),('Qualified NSD',g.to_dict('records'))]):
            bottom=0;x=j*2.8+k
            for field,color,label in [('miss_seconds','#D55E00','Miss'),('confusion_seconds','#0072B2','Confusion'),('false_alarm_seconds','#009E73','False alarm')]:
                value=100*sum(r[field] for r in records_)/den
                axes[0].bar(x,value,bottom=bottom,color=color,width=.7,label=label if j==k==0 else None);bottom+=value
                fig_data.append(dict(split=split,stage=name,metric=field,percentage=value))
        a=next(a for a in aggregate if a['split']==split)
        axes[1].bar(j-.18,a['recovered'],width=.34,color='#009E73',label='Recovered activity' if j==0 else None)
        axes[1].bar(j+.18,a['damaged'],width=.34,color='#D55E00',label='Lost prior coverage' if j==0 else None)
        axes[1].text(j-.18,a['recovered']+.12,str(a['recovered']),ha='center',fontsize=7)
        axes[1].text(j+.18,a['damaged']+.12,str(a['damaged']),ha='center',fontsize=7)
        fig_data.extend([dict(split=split,stage='Qualified NSD',metric='recovered_activity',utterances=a['recovered']),
                         dict(split=split,stage='Qualified NSD',metric='damaged_previous_activity',utterances=a['damaged'])])
    axes[0].set(xticks=[0,1,2.8,3.8],xticklabels=['Dev\nSC','Dev\nNSD*','Test\nSC','Test\nNSD*'],ylabel='Diarization error (%)');axes[0].legend(frameon=False,fontsize=7,ncol=3,loc='lower left',bbox_to_anchor=(0,1.02));axes[0].margins(y=.2)
    axes[1].set(xticks=[0,1],xticklabels=['Dev (6 records)','Test (54 records)'],ylabel='Utterances (count)');axes[1].legend(frameon=False,fontsize=7);axes[1].margins(y=.2)
    for ax in axes:ax.grid(axis='y',alpha=.18)
    fig.tight_layout();save(fig,'nsd_full_failure_and_damage','All LibriCSS records, original SC estimated priors and unchanged qualified four-slot NSD session adapter. *The NSD branch of the published SC checkpoint is not verified as the independently trained RTM or MCA model. Left: zero-collar overlap-including DER with stage-optimal assignment. Right: original session IDs fixed, recovery <5% to >=50% activity recall, damage >=50% to <50%. These are activity outcomes, not recovered words. Test has nine parent sessions; bootstrap intervals and detailed time ledgers accompany the figure in nsd_full_cohort/summary.json.',pd.DataFrame(fig_data))
    from matplotlib.colors import ListedColormap
    fig,axes=plt.subplots(1,2,figsize=(7.05,3.1),gridspec_kw={'width_ratios':[1.2,1]})
    axes[0].pcolormesh(np.arange(5)-.5,np.arange(len(values)+1)-.5,values,
        cmap=ListedColormap(['#EDF0F2','#0072B2']),vmin=0,vmax=1,rasterized=False)
    axes[0].set_ylim(len(values)-.5,-.5)
    labels=['2 ch','4 ch','7 ch','NSD*'];axes[0].set(xticks=range(4),xticklabels=labels,xlabel='Recovery action',ylabel='Initially missed utterance (fixed ID order)',title='All 301 initial test misses')
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color='#0072B2',label='Recovered activity'),Patch(color='#EDF0F2',label='Not recovered')],
        loc='upper center',bbox_to_anchor=(.5,-.2),ncol=2,frameon=False,fontsize=6.5)
    ys=np.arange(4);colors=['#D55E00','#009E73','#0072B2','#CC79A7']
    axes[1].barh(ys,[a['recovered'] for a in comp['actions']],color=colors,alpha=.7)
    axes[1].barh(ys,[a['unique'] for a in comp['actions']],color=colors,hatch='//',edgecolor='#263238')
    for y,a in zip(ys,comp['actions']):axes[1].text(a['recovered']+2,y,f"{a['recovered']} ({a['unique']} unique)",va='center',fontsize=7)
    axes[1].axvline(comp['union_recovered'],ls='--',color='#263238',label='GT oracle union');axes[1].set(yticks=ys,yticklabels=labels,xlim=(0,301),xlabel='Recovered activity (utterances)');axes[1].invert_yaxis();axes[1].legend(frameon=False,fontsize=7)
    fig.tight_layout();save(fig,'nsd_spatial_recovery_complementarity','All301initial SC test misses, fixed original speaker assignment and coverage thresholds. Blue means activity coverage reaches50%; gray means it does not. Actions are three microphone subsets of the same statistical WPE/cACGMM predecessor and one qualified SC-checkpoint NSD component (*), not four full reproduced models. Right: total recovered and hatched unique recoveries; the vertical line is the per-utterance GT-aware union, which ignores compute and possible damage to other utterances. Raw matrix and parent-cluster confidence intervals are retained.',pd.DataFrame(comp['actions']))
    print(json.dumps({k:v for k,v in result.items() if k!='source_hashes'},indent=2))


if __name__=='__main__':main()
