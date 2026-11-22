"""Matched 2/4/7channel activity recovery and original-capacity strata."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from evaluation.io import read_jsonl,write_jsonl,digest
from evaluation.records import attach_prediction
from evaluation.activity_change import identity_activity_ledger
from experiments.initial_clustering_analysis import bootstrap_ratio,condition
from experiments.figures import plt,save

ROOT=Path('results/metrics/estimated_spatial_channels')


def main():
    complete=json.loads((ROOT/'completion.json').read_text());assert complete['recordings']==120
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'}
    full_sessions=pd.read_csv('results/tables/estimated_spatial_full_sessions.csv').set_index('session')
    costs={(r['profile'],r['split'],r['index']):r['wall_seconds'] for r in json.loads((ROOT/'commands.json').read_text())}
    records=[];actions=[];summaries=[];source_hashes={}
    for split in ['dev','test']:
        initial=Path(f'results/metrics/espnet_libricss_sc_{split}')
        old_metrics={r['session']:r for r in read_jsonl(initial/'evaluation/metrics.jsonl')}
        old_predictions={r['session']:r for r in read_jsonl(initial/'predictions.jsonl')}
        old_utterances={r['utterance_id']:r for r in read_jsonl(initial/'evaluation/utterances.jsonl')}
        for profile,subset in [('channel2',[0,1]),('channel4',[0,2,4,6]),('channel7',list(range(7)))]:
            base=ROOT/profile if profile!='channel7' else Path('results/metrics/estimated_spatial_full')
            metrics={r['session']:r for r in read_jsonl(base/split/'evaluation/metrics.jsonl')}
            preds=read_jsonl(base/split/'predictions.jsonl')
            for index,pred in enumerate(preds):
                session=pred['session'];s=sessions[session];before=old_metrics[session];after=metrics[session]
                elapsed=costs[(profile,split,index)] if profile!='channel7' else float(full_sessions.loc[session].additional_wall_seconds)
                run=base/split/f'{index:03d}'/'run.json';source_hashes[str(run)]=digest(run)
                fixed=dict(after,mapping=before['mapping'])
                rows=attach_prediction(s,'array',pred['baseline'],pred['segments'],fixed,.05)
                for r in rows:
                    old=old_utterances[r['utterance_id']];a=old['mapped_activity_recall'];b=r['mapped_activity_recall']
                    r.update(action=profile,channel_subset=subset,initial_mapped_activity_recall=a,initial_miss=a<.05,
                        recovery_success=a<.05 and b>=.5,damaged_previous_activity=a>=.5 and b<.5,
                        recovery_action=profile,recovery_identity_mapping='Initial SC session mapping frozen',
                        false_recovery=None,asr_error=None,compute_cost=None,runtime=elapsed,
                        runtime_scope='Full successful recording action including measured outer-process time where available; not additive over utterances')
                    records.append(r)
                ledger=identity_activity_ledger(s['utterances'],old_predictions[session]['segments'],pred['segments'],s['uem'],before['mapping'])
                row=dict(split=split,session=session,leakage_group=s['leakage_group'],profile=profile,channels=len(subset),
                    channel_subset=','.join(map(str,subset)),condition=condition(session),state_capacity_extension=pred['state_capacity_extension'],
                    initial_count=before['predicted_count'],after_count=after['predicted_count'],
                    DER=after['DER'],JER=after['JER'],error_seconds=sum(after[k] for k in ['miss_seconds','false_alarm_seconds','confusion_seconds']),
                    reference_speaker_seconds=after['reference_speaker_seconds'],initial_misses=sum(r['initial_miss'] for r in rows),
                    recovered_activity=sum(r['recovery_success'] for r in rows),damage_utterances=sum(r['damaged_previous_activity'] for r in rows),
                    after_misses=sum(r['utterance_level_miss'] for r in rows),additional_wall_seconds=elapsed,
                    gained_correct_seconds=ledger['gained_correct_seconds'],lost_correct_seconds=ledger['lost_correct_seconds'],
                    false_alarm_seconds=after['false_alarm_seconds'],false_alarm_delta_seconds=after['false_alarm_seconds']-before['false_alarm_seconds'])
                actions.append(row)
    frame=pd.DataFrame(actions);utterances=pd.DataFrame(records);assert len(frame)==180 and len(utterances)==15069
    write_jsonl('results/failure_analysis/spatial_channel_utterances.jsonl',records)
    frame.to_csv('results/tables/spatial_channel_actions.csv',index=False)
    for split in ['dev','test']:
        for scope in ['all','original_capacity','nine_state_extension']:
            for profile,g in frame[frame.split==split].groupby('profile'):
                if scope=='original_capacity':g=g[~g.state_capacity_extension]
                if scope=='nine_state_extension':g=g[g.state_capacity_extension]
                summaries.append(dict(split=split,scope=scope,profile=profile,recordings=len(g),parents=int(g.leakage_group.nunique()),
                    DER=bootstrap_ratio(g,'error_seconds','reference_speaker_seconds'),mean_JER=float(g.JER.mean()),
                    recovered_activity=int(g.recovered_activity.sum()),damage_utterances=int(g.damage_utterances.sum()),
                    initial_misses=int(g.initial_misses.sum()),after_misses=int(g.after_misses.sum()),
                    additional_wall_seconds=float(g.additional_wall_seconds.sum()),
                    gained_correct_seconds=float(g.gained_correct_seconds.sum()),lost_correct_seconds=float(g.lost_correct_seconds.sum()),
                    false_alarm_seconds=float(g.false_alarm_seconds.sum())))
    test=frame[frame.split=='test'];u=utterances[(utterances.split=='test')&utterances.initial_miss]
    matrix=u.pivot(index='utterance_id',columns='action',values='recovery_success').reindex(columns=['channel2','channel4','channel7'])
    assert matrix.notna().all().all() and len(matrix)==301
    matrix.to_csv('results/recovery_oracle/spatial_channel_success_matrix.csv')
    v=matrix.to_numpy(bool);union=v.any(1);totals=v.sum(0);unique=(v&(v.sum(1)==1)[:,None]).sum(0)
    complement=dict(initial_misses=len(matrix),union_recovered=int(union.sum()),best_fixed_recovered=int(totals.max()),
        oracle_gap=int(union.sum()-totals.max()),per_action={a:dict(recovered=int(totals[i]),unique=int(unique[i])) for i,a in enumerate(matrix.columns)},
        interpretation='Per-utterance GT activity oracle without compute limit; actions can differ within a recording; not an inference policy or lexical recovery')
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.8),gridspec_kw={'width_ratios':[1.5,1]});table=[]
    conditions=['0L','0S','OV10','OV20','OV30','OV40'];colors=['#D55E00','#009E73','#0072B2']
    for j,(profile,color,label) in enumerate(zip(matrix.columns,colors,['2 ch [0,1]','4 ch [0,2,4,6]','7 ch (full)'])):
        for i,c in enumerate(conditions):
            g=test[(test.profile==profile)&(test.condition==c)];mean,lo,hi=bootstrap_ratio(g,'error_seconds','reference_speaker_seconds')
            x=i+(j-1)*.23;axes[0].bar(x,100*mean,width=.21,color=color,label=label if i==0 else None)
            axes[0].vlines(x,100*lo,100*hi,color='#222',lw=.8)
            table.append(dict(panel='DER',profile=profile,condition=c,value=mean,ci_low=lo,ci_high=hi,n=len(g)))
        g=test[test.profile==profile];axes[1].bar(j,g.additional_wall_seconds.sum()/60,color=color,width=.6)
        table.append(dict(panel='Cost',profile=profile,value=float(g.additional_wall_seconds.sum()/60),unit='min',n=len(g)))
    axes[0].set(xticks=range(6),xticklabels=conditions,xlabel='Released overlap condition',ylabel='Diarization error (%)')
    axes[0].legend(frameon=False,fontsize=6.2,loc='lower left',bbox_to_anchor=(0,1.02),ncol=3)
    axes[1].set(xticks=range(3),xticklabels=['2','4','7'],xlabel='Physical channels',ylabel='Added processing time (min)')
    for ax in axes:ax.grid(axis='y',alpha=.16);ax.margins(y=.15)
    fig.tight_layout()
    save(fig,'estimated_spatial_channel_ablation','Matched input-channel ablation on all 54 LibriCSS test recordings. The original estimated SC priors, WPE/cACGMM/VAD equations, 90 s windows and seed are unchanged; only fixed physical indices [0,1], [0,2,4,6] and all 7 channels differ. These are selected subsets, not optimal subsets of each size, and no geometry is invented. DER uses independently optimal assignments; error bars are 95% parent-cluster bootstrap intervals over nine parents. Timing includes measured successful processing and outer startup where available, excludes the earlier failed 7-channel attempt, and is not failure-inclusive campaign latency. The same explicit nine-state allocation extension is separately tabulated for every profile. No trained MCA or ASR result is implied.',pd.DataFrame(table))
    fig,axes=plt.subplots(2,1,figsize=(7.05,3.6),gridspec_kw={'height_ratios':[1,1.2]})
    axes[0].pcolormesh(np.arange(len(matrix)+1),np.arange(4),v.T,cmap=ListedColormap(['#E8EDF0','#0072B2']),vmin=0,vmax=1,rasterized=False)
    axes[0].set(yticks=np.arange(3)+.5,yticklabels=['2 ch','4 ch','7 ch'],xlabel='Initially missed utterance (lexicographic ID order)');axes[0].invert_yaxis()
    axes[0].legend(handles=[Patch(color='#0072B2',label='Recovered activity'),Patch(color='#E8EDF0',label='Not recovered')],frameon=False,ncol=2,fontsize=7,loc='lower left',bbox_to_anchor=(0,1.02))
    recovered_bars=axes[1].bar(np.arange(3)-.17,totals,width=.3,color='#0072B2',label='All recovered')
    unique_bars=axes[1].bar(np.arange(3)+.17,unique,width=.3,color='#D55E00',label='Unique to this subset')
    axes[1].bar_label(recovered_bars,padding=3,fontsize=6.5)
    axes[1].bar_label(unique_bars,padding=3,fontsize=6.5)
    axes[1].axhline(union.sum(),color='#009E73',ls='--',lw=1,label=f'Per-utterance oracle: {union.sum()}')
    axes[1].set(xticks=range(3),xticklabels=['2 ch [0,1]','4 ch [0,2,4,6]','7 ch (full)'],ylabel='Recovered utterances\n(count)',xlabel='Fixed input-channel subset')
    axes[1].margins(y=.3);axes[1].grid(axis='y',alpha=.16);axes[1].legend(frameon=False,fontsize=6.5,loc='lower left',bbox_to_anchor=(0,1.02),ncol=3)
    fig.tight_layout()
    save(fig,'estimated_spatial_channel_recovery','All 301 initially missed LibriCSS test utterances evaluated under the same initial session identity assignment. Recovery means mapped coverage changes from <5% to >=50%; it is not word recognition or new-identity discovery. Top: complete measured success matrix for the three fixed physical-channel subsets, with no outcome sorting. Bottom: all and unique successes plus their GT-aware per-utterance union. The oracle may choose different subsets within a recording and ignores compute, whereas the measured-cost study chooses at most one whole-recording action. Other channel combinations are unmeasured; results cannot establish an optimal channel count or causal effect of microphone geometry.',pd.DataFrame([dict(profile=a,**complement['per_action'][a],oracle_union=complement['union_recovered'],oracle_gap=complement['oracle_gap']) for a in matrix.columns]))
    result=dict(status='completed_matched_channel_ablation',additional_recordings=120,additional_windows=1560,
        aggregate=summaries,utterance_action_records=len(records),complementarity=complement,
        protocol_sha256=digest(ROOT/'protocol.json'),analysis_sha256=digest(__file__),source_hashes=source_hashes,
        limitations=['Only three fixed channel subsets','Activity recovery under inherited IDs, no ASR/acoustic-artifact evaluation',
        'Same statistical predecessor, not three models or full trained MCA','Nine-state extension separately reported','Post-hoc corpus extension, not newly untouched test'])
    (ROOT/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='source_hashes'},indent=2))


if __name__=='__main__':main()
