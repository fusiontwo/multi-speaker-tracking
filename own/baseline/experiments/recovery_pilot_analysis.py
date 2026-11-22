"""Restricted C/D/E evidence: measured oracle segments and timed ASR phrases.

Never relabel lexical misses as speaker misses. A segment is the cost unit,
because one separation action processes both utterances simultaneously.
"""
from pathlib import Path
import dataclasses,json,time
import numpy as np
import pandas as pd
from scipy.optimize import milp,Bounds,LinearConstraint
from matplotlib.colors import ListedColormap
from evaluation.io import read_jsonl,load_audio,write_jsonl,digest
from experiments.arraydps_asr import normalize
from experiments.figures import save,plt

LABELS={'raw_channel_0':'Raw ch. 0','arraydps_3ch':'ArrayDPS · 3 ch.',
        'oracle_cacgmm_mvdr_2ch':'Oracle MVDR · 2 ch.',
        'oracle_cacgmm_mvdr_4ch':'Oracle MVDR · 4 ch.',
        'oracle_cacgmm_mvdr_7ch':'Oracle MVDR · 7 ch.'}
COLORS=['#777777','#CC79A7','#E69F00','#56B4E9','#009E73']


def phrase_matches(output,reference,start,end,tolerance):
    tokens=normalize(reference);matches=[];lexical=False
    if not tokens:raise ValueError('Empty reference phrase')
    for stream,segments in output['segments'].items():
        words=[]
        for segment in segments:
            for word in segment.get('words') or []:
                words.extend((token,word['start'],word['end']) for token in normalize(word['word']))
        sequence=[w[0] for w in words]
        for i in range(len(sequence)-len(tokens)+1):
            if sequence[i:i+len(tokens)]!=tokens:continue
            lexical=True;a,b=words[i][1],words[i+len(tokens)-1][2]
            if abs(a-start)<=tolerance and abs(b-end)<=tolerance:
                matches.append(dict(stream=stream,start=a,end=b))
    return dict(timed_phrase_correct=bool(matches),lexical_phrase_any_time=lexical,
                timed_matches=matches,duplicate_phrase_streams=max(0,len({m['stream'] for m in matches})-1))


def budget_oracle(rows,budget,no_damage=False):
    if not rows or budget<=0:return []
    cases=sorted({r['case'] for r in rows});cost=np.array([r['seconds'] for r in rows])
    gains=np.array([r['gain'] for r in rows]);damage=np.array([r['damage'] for r in rows])
    incidence=np.array([[r['case']==case for r in rows] for case in cases],float)
    upper=np.array([(r['gain']>0 and (not no_damage or r['damage']==0)) for r in rows],float)
    constraints=LinearConstraint(np.vstack((cost,incidence)),np.zeros(len(cases)+1),np.r_[budget,np.ones(len(cases))])
    result=milp(c=-gains,integrality=np.ones(len(rows)),
                bounds=Bounds(np.zeros(len(rows)),upper),
                constraints=constraints,
                options={'mip_rel_gap':0.})
    if not result.success:raise RuntimeError(result.message)
    optimum=round(float(gains@np.rint(result.x)))
    # Exact lexicographic second solve. Tiny objective epsilons can fall below
    # the MILP solver's tolerance and must not be used to claim minimum cost.
    result=milp(c=cost,integrality=np.ones(len(rows)),bounds=Bounds(np.zeros(len(rows)),upper),
        constraints=[constraints,LinearConstraint(gains, optimum, optimum)],options={'mip_rel_gap':0.})
    if not result.success:raise RuntimeError(result.message)
    selected=[r for r,v in zip(rows,result.x) if v>.5]
    if sum(r['seconds'] for r in selected)>budget+1e-6:raise AssertionError('Budget exceeded')
    return selected


def prefix_policy(rows,budget,case_order,choose):
    chosen=[];used=0.
    for case in case_order:
        r=choose([r for r in rows if r['case']==case])
        if used+r['seconds']<=budget:
            chosen.append(r);used+=r['seconds']
        else:
            # A fixed ordered prefix gives nested runs as budget increases.
            # Skipping expensive items could displace successful later items
            # at larger budgets and confound the cost--recovery comparison.
            break
    return chosen


def main():
    cfg_path=Path('configs/recovery_pilot_analysis.json');cfg=json.loads(cfg_path.read_text())
    cases=json.loads(Path('configs/arraydps_overlap_candidates.json').read_text());records=[];metrics=[];action_rows=[];quality={};quality_seconds=0.
    sessions=read_jsonl('results/manifests/sessions.jsonl');uncertainty={};shared_base_asr=0.
    conditions={r['utterance_id']:r for r in read_jsonl('results/failure_analysis/ground_truth_utterances.jsonl') if r['dataset']=='libricss'}
    for i,c in enumerate(cases):
        arrdir=Path('results/metrics/arraydps_overlap_v2')/f'case_{i:02d}'
        arr=json.loads((arrdir/'asr.json').read_text());run=json.loads((arrdir/'run.json').read_text())
        mv=json.loads((Path('results/metrics/mvdr_oracle_pilot')/f'case_{i:02d}/result.json').read_text())
        if mv['asr_sha256']!=arr['checkpoint_sha256']:raise ValueError('ASR comparability failure')
        outputs={**arr['outputs'],**mv['outputs']};raw=outputs['raw_channel_0']
        logs=[s['avg_logprob'] for segs in raw['segments'].values() for s in segs]
        uncertainty[i]=-float(np.mean(logs)) if logs else None
        shared_base_asr+=raw['asr_seconds']
        # Inference-time heuristic computed solely from raw audio, never the GT.
        t=time.perf_counter();s=next(s for s in sessions if s['dataset']=='libricss' and s['session']==c['session'])
        audio,sr=load_audio(s['recordings'][0],c['start'],c['end'])
        power=np.abs(np.fft.rfft(audio,axis=0))**2+1e-12
        inv_flat=np.mean(power,axis=0)/np.exp(np.mean(np.log(power),axis=0))
        for action,out in mv['outputs'].items():quality[i,action]=float(inv_flat[out['channel_subset']].mean())
        quality_seconds+=time.perf_counter()-t
        correctness={}
        for action,out in outputs.items():
            correctness[action]=[]
            for u in c['utterances']:
                result=phrase_matches(out,u['text'],u['start']-c['start'],u['end']-c['start'],cfg['boundary_tolerance_seconds'])
                correctness[action].append(result['timed_phrase_correct'])
                records.append(dict(conditions[u['utterance_id']],case=i,dataset='libricss',session=c['session'],recording='array',
                    utterance_id=u['utterance_id'],ground_truth_speaker=u['speaker'],start=u['start'],end=u['end'],
                    action=action,reference=u['text'],**result,speaker_miss=None,speaker_confusion=None,
                    false_acoustic_recovery=None,artifact=None,session_speaker_tracking=False,
                    interpretation='timed exact lexical phrase proxy, not speaker recovery'))
            if action in mv['outputs']:
                seconds=out['measured_processing_seconds']+mv['shared_audio_read_seconds'];orc=out['orcwer']
            else:
                sep=run['preprocessing_seconds']+run['measurements'][0]['sampling_and_postfilter_seconds'] if action=='arraydps_3ch' else 0.
                seconds=sep+out['asr_seconds']
                from meeteval.wer.wer.orc import orc_word_error_rate
                orc=dataclasses.asdict(orc_word_error_rate(list(arr['references'].values()),out['hypotheses']))
            metrics.append(dict(case=i,action=action,reference_words=out['cpwer']['length'],cp_errors=out['cpwer']['errors'],
                orc_errors=orc['errors'],cpWER=out['cpwer']['error_rate'],orcWER=orc['error_rate'],
                measured_seconds=seconds,audio_seconds=c['duration']))
            for record in records[-len(c['utterances']):]:
                record.update(baseline_prediction=out['hypotheses'],recovery_action=action,
                    channel_subset=out.get('channel_subset', [0,1,2] if action=='arraydps_3ch' else [0]),
                    prediction_status='completed_segment_ASR_only',runtime=seconds,
                    runtime_scope='whole segment action, repeated here; aggregate once per case/action',
                    compute_cost=None,asr_error=None,asr_error_note='Timed phrase criterion is separate from word-aligned ASR error',
                    initial_activity_provenance='oracle' if action in mv['outputs'] else None)
        base=np.array(correctness['raw_channel_0'])
        for action in outputs:
            if action=='raw_channel_0':continue
            current=np.array(correctness[action]);cost=next(r['measured_seconds'] for r in metrics if r['case']==i and r['action']==action)
            action_rows.append(dict(case=i,action=action,gain=int((~base&current).sum()),damage=int((base&~current).sum()),
                correct=int(current.sum()),seconds=cost,quality=quality.get((i,action)),uncertainty=uncertainty[i]))
            for j,record in enumerate([r for r in records if r['case']==i and r['action']==action]):
                record['new_timed_phrase_recovery']=bool(not base[j] and current[j])
                record['lost_timed_phrase']=bool(base[j] and not current[j])
    ut=pd.DataFrame(records);table=pd.DataFrame(metrics);actions=list(LABELS);additional=actions[1:]
    pivot=ut.pivot(index=['case','utterance_id'],columns='action',values='timed_phrase_correct').loc[:,actions]
    matrix=pivot.to_numpy(bool);baseline=matrix[:,0];new=matrix[:,1:]&~baseline[:,None]
    missed=int((~baseline).sum());new_any=new.any(axis=1)
    unique=[int((new[:,k]&(new.sum(axis=1)==1)).sum()) for k in range(new.shape[1])]
    complementarity=dict(unit='timed exact lexical phrase on oracle segments',total_utterances=len(matrix),
        baseline_correct=int(baseline.sum()),baseline_incorrect=missed,any_action_new_correct=int(new_any.sum()),
        best_fixed_new_correct=int(new.sum(0).max()),unconstrained_per_utterance_oracle_gap=int(new_any.sum()-new.sum(0).max()),
        unique_new_correct=dict(zip(additional,unique)),per_action_new_correct=dict(zip(additional,map(int,new.sum(0)))),
        per_action_lost_correct=dict(zip(additional,map(int,(baseline[:,None]&~matrix[:,1:]).sum(0)))),
        oracle_note='Per-utterance union may require multiple actions on a segment; budget oracle instead permits one action per segment')
    budgets=[];case_order=list(range(len(cases)));rng=np.random.default_rng(cfg['random_seed'])
    random_order=rng.permutation(case_order).tolist();random_actions={i:additional[int(rng.integers(len(additional)))] for i in case_order}
    confidence_order=sorted(case_order,key=lambda i:-(uncertainty[i] if uncertainty[i] is not None else float('inf')))
    for budget in cfg['budgets_seconds']:
        fixed={action:prefix_policy(action_rows,budget,case_order,lambda rs,a=action:next(r for r in rs if r['action']==a)) for action in additional}
        best=max(fixed,key=lambda a:(sum(r['gain'] for r in fixed[a]),-sum(r['seconds'] for r in fixed[a])))
        chosen={'Best fixed (post hoc)':fixed[best],'Fixed full-channel':fixed[cfg['fixed_action']],
                'Random':prefix_policy(action_rows,budget,random_order,lambda rs:next(r for r in rs if r['action']==random_actions[rs[0]['case']])),
                'Confidence':prefix_policy(action_rows,budget,confidence_order,lambda rs:next(r for r in rs if r['action']==cfg['fixed_action'])),
                'Channel quality':prefix_policy(action_rows,max(0,budget-quality_seconds),case_order,
                    lambda rs:max((r for r in rs if r['quality'] is not None),key=lambda r:r['quality'])) if budget>=quality_seconds else [],
                'Oracle':budget_oracle(action_rows,budget),'Oracle no damage':budget_oracle(action_rows,budget,True)}
        fixed_oracles=[budget_oracle([r for r in action_rows if r['action']==action],budget) for action in additional]
        chosen['Fixed-action oracle schedule']=max(fixed_oracles,key=lambda rs:(sum(r['gain'] for r in rs),-sum(r['seconds'] for r in rs)))
        for policy,selected in chosen.items():
            overhead=quality_seconds if policy=='Channel quality' and budget>=quality_seconds else 0.
            budgets.append(dict(policy=policy,budget_seconds=budget,measured_additional_seconds=sum(r['seconds'] for r in selected)+overhead,
                new_correct=sum(r['gain'] for r in selected),lost_correct=sum(r['damage'] for r in selected),
                recovery_recall=sum(r['gain'] for r in selected)/missed if missed else None,
                selected=[dict(case=r['case'],action=r['action']) for r in selected],
                baseline_asr_seconds=shared_base_asr,scope=cfg['cost_scope']))
    aggregate=[]
    for action,g in table.groupby('action',sort=False):
        aggregate.append(dict(action=action,cases=len(g),cpWER=float(g.cp_errors.sum()/g.reference_words.sum()),
            orcWER=float(g.orc_errors.sum()/g.reference_words.sum()),measured_RTF=float(g.measured_seconds.sum()/g.audio_seconds.sum()),
            new_correct=complementarity['per_action_new_correct'].get(action,0),lost_correct=complementarity['per_action_lost_correct'].get(action,0)))
    summary=dict(status='restricted_development_oracle_lexical_recovery_diagnostic',aggregate=aggregate,
        complementarity=complementarity,independent_clusters=1,confidence_interval=None,
        source_count_and_boundaries='oracle for all separator actions',mvdr_initialization='additional GT activity information',
        channel_quality_measured_seconds=quality_seconds,shared_raw_asr_seconds=shared_base_asr,
        analysis_protocol_sha256=digest(cfg_path),limitations=cfg['limitations'])
    Path('results/recovery_oracle/pilot_summary.json').write_text(json.dumps(summary,indent=2))
    write_jsonl('results/recovery_oracle/pilot_budget_results.jsonl',budgets)
    write_jsonl('results/recovery_oracle/pilot_segment_actions.jsonl',action_rows)
    write_jsonl('results/failure_analysis/pilot_timed_phrase_records.jsonl',records)
    table.to_csv('results/tables/recovery_pilot_metrics.csv',index=False)
    bd=pd.DataFrame(budgets)
    fig,ax=plt.subplots(figsize=(7.05,3.7))
    ax.pcolormesh(matrix.astype(int),cmap=ListedColormap(['#F4F4F4','#0072B2']),vmin=0,vmax=1,edgecolors='white',linewidth=.45)
    ax.set(xticks=np.arange(len(actions))+.5,xticklabels=[LABELS[a] for a in actions],
        yticks=np.arange(len(matrix))+.5,yticklabels=[f'{i:02d}:{j}' for i in case_order for j in range(2)],
        ylabel='Segment ID : reference utterance',xlabel='Processing action (oracle conditions differ)')
    ax.invert_yaxis();ax.tick_params(axis='x',labelsize=7);ax.tick_params(axis='y',labelsize=6)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor='#0072B2',label='Timed exact phrase'),Patch(facecolor='#F4F4F4',edgecolor='#AAAAAA',label='Criterion not met')],
              loc='lower left',bbox_to_anchor=(0,1.01),ncol=2,frameon=False,fontsize=7)
    fig.tight_layout()
    save(fig,'recovery_pilot_success_matrix','Measured timed lexical success for 20 reference utterances in ten prespecified LibriCSS development segments. A full normalized reference phrase must occur in an ASR stream with both endpoints within 0.5 s of the reference. This is a transcription proxy, not session speaker detection. All separator actions use oracle boundaries/count; MVDR additionally uses GT activity to initialize cACGMM. Blue cells do not certify absence of extra words or acoustic artifacts. One independent parent session; no population confidence interval.',ut)
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.9));xx=np.arange(len(additional))
    gains=np.array([complementarity['per_action_new_correct'][a] for a in additional]);uniq=np.array(unique)
    axes[0].bar(xx,gains-uniq,color='#56B4E9',label='Shared recovery');axes[0].bar(xx,uniq,bottom=gains-uniq,color='#0072B2',label='Unique recovery')
    axes[0].set(xticks=xx,xticklabels=['ArrayDPS\n3 ch.','MVDR\n2 ch.','MVDR\n4 ch.','MVDR\n7 ch.'],ylabel='New timed exact phrases (count)');axes[0].legend(frameon=False,fontsize=7)
    axes[1].bar(['Best fixed','Per-utterance\nunion'],[int(gains.max()),int(new_any.sum())],color=['#56B4E9','#0072B2'],width=.55)
    axes[1].set(ylabel='New timed exact phrases (count)',ylim=(0,max(missed,1)))
    for ax in axes:ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig,'recovery_pilot_complementarity','Unique and shared timed lexical recoveries among the measured actions, relative to raw-channel ASR. The union is an analysis-only per-utterance upper bound and may require more than one action on a segment. MVDR uses additional oracle activity; bars are not a fair ranking of learned systems. Counts come from 20 utterances in one independent parent session.',pd.DataFrame([dict(action=a,new_correct=int(g),unique=int(u)) for a,g,u in zip(additional,gains,uniq)]))
    fig,axes=plt.subplots(1,2,figsize=(7.05,3.7),gridspec_kw={'width_ratios':[1.55,1]})
    colors=['#0072B2','#009E73','#999999','#E69F00','#CC79A7','#172B3A','#56B4E9','#D55E00']
    for policy,color in zip(bd.policy.unique(),colors):
        g=bd[bd.policy==policy]
        linestyle={'Oracle':'-','Oracle no damage':':','Fixed-action oracle schedule':'--'}.get(policy,'-')
        axes[0].step(g.budget_seconds,100*g.recovery_recall,where='post',label=policy,color=color,lw=1.3,linestyle=linestyle)
    axes[0].set(xlabel='Additional warm processing budget (s)',ylabel='Timed lexical recovery recall (%)',xlim=(0,120),ylim=(-2,102))
    axes[0].grid(alpha=.18)
    fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,fontsize=6.7,loc='lower center',ncol=3)
    for action,color in zip(additional,COLORS[1:]):
        x=complementarity['per_action_new_correct'][action];y=complementarity['per_action_lost_correct'][action]
        axes[1].scatter(x,y,s=48,color=color,label=LABELS[action],edgecolors='white',linewidth=.5)
        offset=(4,4) if action!='oracle_cacgmm_mvdr_7ch' else (-15,9)
        axes[1].annotate('ArrayDPS' if action=='arraydps_3ch' else action.split('_')[-1],(x,y),xytext=offset,textcoords='offset points',fontsize=7)
    axes[1].set(xlabel='New timed exact phrases (count)',ylabel='Lost previously correct phrases (count)',
                xlim=(-.7,max(gains)+2),ylim=(-.4,max(complementarity['per_action_lost_correct'].values())+1.2))
    axes[1].grid(alpha=.18);fig.tight_layout(rect=(0,.22,1,1))
    save(fig,'recovery_pilot_compute_damage','Exploratory development budget and damage analysis. Left: the exact multiple-choice integer-program oracle chooses at most one measured action per two-utterance segment; model selection for the best fixed curve is post hoc. The fixed-action oracle schedule also selects segments with GT, separating the value of selective reprocessing from changing actions. Action costs include separation and ASR, with measured channel-quality overhead charged to its policy. Baseline ASR is shared and reported separately; realistic candidate detection is unavailable, so this is not end-to-end scheduler latency. Right: newly satisfied versus lost timed-phrase criteria, not verified acoustic false recovery. Only budgets up to 120 s are displayed; full data retain larger budgets. One independent parent session.',bd.drop(columns=['selected']))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
