"""Complete LibriCSS spatial-component evaluation with fixed-ID damage accounting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from evaluation.io import read_jsonl,write_jsonl,digest
from evaluation.records import attach_prediction
from evaluation.activity_change import identity_activity_ledger
from experiments.initial_clustering_analysis import bootstrap_ratio,condition
from experiments.figures import plt,save,ci

ROOT=Path('results/metrics/estimated_spatial_full')


def recovery_interval(frame):
    groups=frame.groupby('leakage_group')[['recovered_activity','initial_misses']].sum().to_numpy(float)
    if groups[:,1].sum()==0:return dict(value=None,ci_low=None,ci_high=None,reason='No initial misses')
    value=float(groups[:,0].sum()/groups[:,1].sum())
    if len(groups)<2:return dict(value=value,ci_low=None,ci_high=None,reason='One parent session')
    rng=np.random.default_rng(2026)
    totals=groups[rng.integers(len(groups),size=(2000,len(groups)))].sum(1)
    valid=totals[:,1]>0;ratios=totals[valid,0]/totals[valid,1]
    lo,hi=np.quantile(ratios,[.025,.975])
    return dict(value=value,ci_low=float(lo),ci_high=float(hi),resamples=2000,
        undefined_zero_miss_resamples=int((~valid).sum()),
        scope='Percentile interval conditional on a nonzero initial-miss denominator; undefined resamples disclosed')


def main():
    complete=json.loads((ROOT/'completion.json').read_text())
    assert complete['recordings']==60
    recovery=json.loads((ROOT/'process_recovery/audit.json').read_text())
    child_cost={(r['split'],r['index']):r['wall_seconds'] for r in recovery['commands']}
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'}
    records=[];session_rows=[];speaker_rows=[];summaries=[];source_hashes={}
    for split,expected in [('dev',6),('test',54)]:
        initial=Path(f'results/metrics/espnet_libricss_sc_{split}')
        old={r['session']:r for r in read_jsonl(initial/'evaluation/metrics.jsonl')}
        old_predictions={r['session']:r for r in read_jsonl(initial/'predictions.jsonl')}
        old_utterances={r['utterance_id']:r for r in read_jsonl(initial/'evaluation/utterances.jsonl')}
        new={r['session']:r for r in read_jsonl(ROOT/split/'evaluation/metrics.jsonl')}
        predictions=read_jsonl(ROOT/split/'predictions.jsonl')
        assert len(old)==len(new)==len(predictions)==expected
        for index,p in enumerate(predictions):
            session=p['session'];s=sessions[session];before=old[session];after=new[session]
            run_path=ROOT/split/f'{index:03d}/run.json'
            run=json.loads(run_path.read_text());source_hashes[str(run_path)]=digest(run_path)
            fixed=dict(after,mapping=before['mapping'])
            rows=attach_prediction(s,'array',p['baseline'],p['segments'],fixed,.05)
            for r in rows:
                previous=old_utterances[r['utterance_id']];a=previous['mapped_activity_recall'];b=r['mapped_activity_recall']
                r.update(initial_mapped_activity_recall=a,initial_miss=a<.05,
                    recovery_success=a<.05 and b>=.5,damaged_previous_activity=a>=.5 and b<.5,
                    recovery_action='estimated_SC_plus_author_spatial_predecessor',
                    channel_subset=list(range(7)),state_capacity_extension=run['entry']['state_capacity_extension'],
                    recovery_identity_mapping='Initial session mapping frozen; no rematching for recovery/damage',
                    false_recovery=None,asr_error=None,compute_cost=None,
                    runtime=child_cost.get((split,index),run['additional_wall_seconds']),runtime_scope='Whole recording successful additional cost; fresh-child startup included where measured; not additive over utterances; failed attempt cost unmeasured')
                records.append(r)
            ledger=identity_activity_ledger(s['utterances'],old_predictions[session]['segments'],p['segments'],s['uem'],before['mapping'])
            for r in ledger['speakers']:
                speaker_rows.append(dict(split=split,session=session,leakage_group=s['leakage_group'],
                    condition=condition(session),state_capacity_extension=run['entry']['state_capacity_extension'],**r))
            row=dict(split=split,session=session,leakage_group=s['leakage_group'],condition=condition(session),
                state_capacity_extension=run['entry']['state_capacity_extension'],initial_count=before['predicted_count'],
                after_count=after['predicted_count'],mapping_changed=before['mapping']!=after['mapping'],
                reference_speaker_seconds=before['reference_speaker_seconds'],
                before_DER=before['DER'],after_DER=after['DER'],before_JER=before['JER'],after_JER=after['JER'],
                before_error_seconds=sum(before[k] for k in ['miss_seconds','false_alarm_seconds','confusion_seconds']),
                after_error_seconds=sum(after[k] for k in ['miss_seconds','false_alarm_seconds','confusion_seconds']),
                utterances=len(rows),initial_misses=sum(r['initial_miss'] for r in rows),
                after_misses=sum(r['utterance_level_miss'] for r in rows),
                recovered_activity=sum(r['recovery_success'] for r in rows),
                damaged_previous_activity=sum(r['damaged_previous_activity'] for r in rows),
                initial_wall_seconds=run['initial_wall_seconds'],additional_wall_seconds=child_cost.get((split,index),run['additional_wall_seconds']),
                fresh_process_overhead_seconds=child_cost.get((split,index),run['additional_wall_seconds'])-run['additional_wall_seconds'],
                audio_seconds=run['entry']['input']['duration'],windows=len(run['windows']),
                gained_correct_seconds=ledger['gained_correct_seconds'],lost_correct_seconds=ledger['lost_correct_seconds'])
            for stage,metric in [('before',before),('after',after)]:
                for key in ['miss_seconds','false_alarm_seconds','confusion_seconds']:row[f'{stage}_{key}']=metric[key]
                for key,value in ledger['stages'][stage].items():row[f'{stage}_{key}']=value
            row['error_delta_seconds']=row['after_error_seconds']-row['before_error_seconds']
            row['false_alarm_delta_seconds']=row['after_false_alarm_seconds']-row['before_false_alarm_seconds']
            session_rows.append(row)
    frame=pd.DataFrame(session_rows);utterance=pd.DataFrame(records);speaker=pd.DataFrame(speaker_rows)
    assert len(frame)==60 and len(utterance)==5023 and len(speaker)==480
    # Both the full cohort and unchanged eight-state-compatible subset are kept.
    for split in ['dev','test']:
        for scope in ['all','original_capacity','nine_state_extension']:
            g=frame[frame.split==split]
            if scope=='original_capacity':g=g[~g.state_capacity_extension]
            if scope=='nine_state_extension':g=g[g.state_capacity_extension]
            if g.empty:continue
            u=utterance[utterance.session.isin(g.session)];sp=speaker[speaker.session.isin(g.session)]
            den=float(g.reference_speaker_seconds.sum())
            summaries.append(dict(split=split,scope=scope,recordings=len(g),parents=int(g.leakage_group.nunique()),
                before_DER=bootstrap_ratio(g,'before_error_seconds','reference_speaker_seconds'),
                after_DER=bootstrap_ratio(g,'after_error_seconds','reference_speaker_seconds'),
                paired_DER_delta=bootstrap_ratio(g,'error_delta_seconds','reference_speaker_seconds'),
                before_mean_JER=float(g.before_JER.mean()),after_mean_JER=float(g.after_JER.mean()),
                before_MI=float(g.before_miss_seconds.sum()/den),after_MI=float(g.after_miss_seconds.sum()/den),
                before_FA=float(g.before_false_alarm_seconds.sum()/den),after_FA=float(g.after_false_alarm_seconds.sum()/den),
                before_CF=float(g.before_confusion_seconds.sum()/den),after_CF=float(g.after_confusion_seconds.sum()/den),
                initial_misses=int(g.initial_misses.sum()),after_misses=int(g.after_misses.sum()),
                recovered_activity=int(g.recovered_activity.sum()),damaged_previous_activity=int(g.damaged_previous_activity.sum()),
                fixed_mapping_exact_speaker_misses_before=int(sp.before_exact_miss.sum()),
                fixed_mapping_exact_speaker_misses_after=int(sp.after_exact_miss.sum()),
                gained_correct_speaker_seconds=float(g.gained_correct_seconds.sum()),lost_correct_speaker_seconds=float(g.lost_correct_seconds.sum()),
                before_false_alarm_seconds=float(g.before_false_alarm_seconds.sum()),after_false_alarm_seconds=float(g.after_false_alarm_seconds.sum()),
                before_reference_silence_prediction_seconds=float(g.before_predicted_during_reference_silence_seconds.sum()),
                after_reference_silence_prediction_seconds=float(g.after_predicted_during_reference_silence_seconds.sum()),
                before_wrong_id_speaker_seconds=float(g.before_wrong_mapped_identity_during_reference_speech_seconds.sum()),
                after_wrong_id_speaker_seconds=float(g.after_wrong_mapped_identity_during_reference_speech_seconds.sum()),
                independently_optimal_mapping_changed_recordings=int(g.mapping_changed.sum()),
                initial_wall_seconds=float(g.initial_wall_seconds.sum()),additional_wall_seconds=float(g.additional_wall_seconds.sum()),
                audio_seconds=float(g.audio_seconds.sum()),
                measured_component_pipeline_RTF=float((g.initial_wall_seconds.sum()+g.additional_wall_seconds.sum())/g.audio_seconds.sum()),
                activity_recovery_rate=recovery_interval(g)))
    frame.to_csv('results/tables/estimated_spatial_full_sessions.csv',index=False)
    speaker.to_csv('results/tables/estimated_spatial_full_speakers.csv',index=False)
    write_jsonl('results/failure_analysis/estimated_spatial_full_utterances.jsonl',records)
    write_jsonl('results/failure_analysis/estimated_spatial_full_speakers.jsonl',speaker_rows)
    test=frame[frame.split=='test'];ut=utterance[utterance.split=='test']
    conditions=['0L','0S','OV10','OV20','OV30','OV40'];plotted=[]
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.9),gridspec_kw={'width_ratios':[1.45,1]})
    for stage,offset,color,label in [('before',-.17,'#656D78','SC'),('after',.17,'#0072B2','SC + spatial')]:
        for i,c in enumerate(conditions):
            g=test[test.condition==c];v,lo,hi=bootstrap_ratio(g,f'{stage}_error_seconds','reference_speaker_seconds')
            axes[0].bar(i+offset,100*v,width=.31,color=color,label=label if i==0 else None)
            axes[0].errorbar(i+offset,100*v,yerr=[[max(0,100*(v-lo))],[max(0,100*(hi-v))]],fmt='none',ecolor='#222',capsize=2,lw=.8)
            plotted.append(dict(panel='DER',condition=c,stage=stage,value=v,ci_low=lo,ci_high=hi,n=len(g)))
    axes[0].set(xticks=range(6),xticklabels=conditions,xlabel='Released overlap condition (9 recordings each)',ylabel='Diarization error (%)')
    axes[0].legend(frameon=False,ncol=2,fontsize=7);axes[0].margins(y=.2)
    for extended,marker,color,label in [(False,'o','#0072B2','Original state capacity'),(True,'^','#D55E00','9-state extension')]:
        g=test[test.state_capacity_extension==extended]
        axes[1].scatter(g.before_DER*100,g.after_DER*100,s=24,marker=marker,color=color,label=label,alpha=.8)
        for r in g.to_dict('records'):plotted.append(dict(panel='Paired DER',session=r['session'],extended=extended,before=100*r['before_DER'],after=100*r['after_DER']))
    bound=max(test.before_DER.max(),test.after_DER.max())*100*1.1
    axes[1].plot([0,bound],[0,bound],ls='--',color='#999',lw=.8)
    axes[1].set(xlabel='SC DER (%)',ylabel='SC + spatial DER (%)',xlim=(0,bound),ylim=(0,bound))
    axes[1].legend(frameon=False,fontsize=6.5,loc='upper left')
    for ax in axes:ax.grid(alpha=.16)
    fig.tight_layout()
    save(fig,'estimated_spatial_full_performance','Estimated SC followed by the original WPE/cACGMM and literal author VAD on all 54 LibriCSS test recordings. No reference activity, identity or count is supplied. Left: pooled zero-collar, overlap-including DER with 95% parent-session bootstrap intervals (nine parent clusters, 2,000 draws). Right: all paired recording results; triangles identify the explicit 8-to-9 VAD-state allocation adaptation when SC estimated nine speakers. Full-cohort and unchanged-capacity aggregates are separately preserved. DER uses an independently optimal assignment at each stage; fixed-initial-ID recovery and damage are evaluated separately. This is the released statistical predecessor, not trained MCA-DCF-DS.',pd.DataFrame(plotted))
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.8));risk=[]
    for i,c in enumerate(conditions):
        g=test[test.condition==c]
        for key,offset,color,label in [('recovered_activity',-.17,'#009E73','Recovered miss'),('damaged_previous_activity',.17,'#D55E00','Damaged prior coverage')]:
            count=int(g[key].sum());axes[0].bar(i+offset,count,width=.31,color=color,label=label if i==0 else None)
            risk.append(dict(panel='Utterances',condition=c,metric=key,value=count,initial_misses=int(g.initial_misses.sum()),n=int(g.utterances.sum())))
        for key,offset,color,label in [('before_false_alarm_seconds',-.17,'#656D78','SC'),('after_false_alarm_seconds',.17,'#0072B2','SC + spatial')]:
            value=float(g[key].sum());axes[1].bar(i+offset,value,width=.31,color=color,label=label if i==0 else None)
            risk.append(dict(panel='False alarm',condition=c,metric=key,value=value,n=len(g)))
    axes[0].set(ylabel='Reference utterances (count)');axes[1].set(ylabel='False-alarm speaker-time (s)')
    for ax in axes:
        ax.set(xticks=range(6),xticklabels=conditions,xlabel='Released overlap condition')
        ax.legend(frameon=False,fontsize=6.5,loc='lower left',bbox_to_anchor=(0,1.02),ncol=2);ax.grid(axis='y',alpha=.16);ax.margins(y=.2)
    fig.tight_layout()
    save(fig,'estimated_spatial_full_recovery_damage','Activity recovery and damage on all 4,479 LibriCSS test utterances, with the initial session-wide speaker assignment frozen. A recovered miss changes mapped coverage from <5% to >=50%; damage changes initially >=50% coverage to <50%. Counts use the existing evaluation thresholds; nine-state allocation cases are included and separately tabulated. False-alarm speaker-time is the independent NIST-style count excess, not a count of hallucinated words. A coarse coverage criterion can report little damage while correct speaker-time is still lost or false activity increases; the exact speaker-time ledger is retained. No lexical or acoustic-artifact claim is made.',pd.DataFrame(risk))
    fig,axes=plt.subplots(1,2,figsize=(7.05,3.0));drows=[]
    for ax,field,bins,labels,xlabel in [
        (axes[0],'duration',[0,2,5,10,20,np.inf],['<2','2–5','5–10','10–20','≥20'],'Utterance duration (s)'),
        (axes[1],'overlap_ratio',[-1e-9,0,.25,.5,1],['0','(0,.25]','(.25,.5]','(.5,1]'],'Utterance overlap ratio')]:
        display_labels=list(labels)
        for name,offset,color,label in [('initial_miss',-.08,'#656D78','SC'),('utterance_level_miss',.08,'#0072B2','SC + spatial')]:
            points=[]
            for i,tick in enumerate(labels):
                g=ut[(ut[field]>bins[i])&(ut[field]<=bins[i+1])] if field=='overlap_ratio' else ut[(ut[field]>=bins[i])&(ut[field]<bins[i+1])]
                if not len(g):continue
                v,lo,hi=ci(g,value=name);points.append((i+offset,100*v))
                ax.vlines(i+offset,100*lo,100*hi,color=color,lw=1)
                drows.append(dict(field=field,bin=tick,stage=label,value=v,ci_low=lo,ci_high=hi,n=len(g)))
                if name=='initial_miss':display_labels[i]=f'{tick}\n(n={len(g)})'
            ax.plot(*np.array(points).T,marker='o',ms=4,color=color,label=label)
        ax.set(xticks=range(len(labels)),xticklabels=display_labels,xlabel=xlabel,ylabel='Missed utterances (%)')
        ax.tick_params(axis='x',labelsize=6.5)
        ax.margins(y=.25);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.16);ax.legend(frameon=False,fontsize=7,loc='lower left',bbox_to_anchor=(0,1.02),ncol=2)
    fig.tight_layout()
    save(fig,'estimated_spatial_full_failure_conditions','Missed-utterance rates before and after estimated-prior spatial refinement on all LibriCSS test utterances, using the initial session identity mapping and the unchanged <5% mapped-coverage criterion. Descriptive duration and overlap bins match the earlier initializer analysis. Sample counts and 95% parent-cluster bootstrap intervals are shown; lines only connect observed bins. These associations are conditional on the released corpus and inherited SC speaker slots, and do not establish a causal acoustic mechanism or seven-model ranking.',pd.DataFrame(drows))
    result=dict(status='complete_60_recording_spatial_predecessor_evaluation',aggregate=summaries,
        recordings=60,utterance_records=len(records),speaker_instances=len(speaker_rows),
        protocol_sha256=digest(ROOT/'protocol.json'),source_hashes=source_hashes,
        analysis_sha256=digest(__file__),activity_ledger_sha256=digest('evaluation/activity_change.py'),
        batch_wall_seconds=complete['batch_wall_seconds'],
        batch_wall_scope=complete['batch_wall_scope'],unmeasured_failure_cost=complete['unmeasured_failure_cost'],
        all_pipeline_wall_seconds_including_batch_overhead=complete['batch_wall_seconds']+float(frame.initial_wall_seconds.sum()),
        all_pipeline_RTF_including_batch_overhead=(complete['batch_wall_seconds']+float(frame.initial_wall_seconds.sum()))/float(frame.audio_seconds.sum()),
        limitations=['Statistical predecessor only; no independent RTM/MC trained separator/adaptation/KD',
            'Ten test recordings require explicit nine-state allocation; separately stratified',
            'SC identities inherited, so missing identities cannot be created',
            'Reference-label activity recovery is not correct transcription or acoustic fidelity',
            'No measured FLOPs or device peak; isolated default-allocator peak measured separately',
            'Long-lived GPU process failed after16recordings; resumed with identical numerics in fresh processes; failed-attempt cost is unmeasured',
            'Post-hoc extension of existing fixed recipe; previously inspected test corpus'])
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='source_hashes'},indent=2))


if __name__=='__main__':main()
