"""Measured recipe sensitivity and a separately labeled expanded pilot oracle.

Original released-code results are retained. The three ArrayDPS recipes are
not three independent models. Oracle MVDR has extra GT activity information.
"""
from pathlib import Path
import dataclasses
import json
import numpy as np
import pandas as pd
from meeteval.wer.wer.orc import orc_word_error_rate
from evaluation.io import read_jsonl,write_jsonl,digest
from experiments.recovery_pilot_analysis import phrase_matches,budget_oracle,prefix_policy
from experiments.figures import plt,save
from matplotlib.colors import ListedColormap,BoundaryNorm

ROOTS={'released':'arraydps_overlap_v2','paper_parameters':'arraydps_paper_parameters','paper_c2':'arraydps_paper_c2'}
LABELS={'raw':'Raw ch. 0','released':'Released code','paper_parameters':'Paper parameters',
        'paper_c2':'Qualified C.2','mvdr2':'Oracle MVDR 2 ch.',
        'mvdr4':'Oracle MVDR 4 ch.','mvdr7':'Oracle MVDR 7 ch.'}


def main():
    cases=json.loads(Path('configs/arraydps_overlap_candidates.json').read_text())
    conditions={r['utterance_id']:r for r in read_jsonl('results/failure_analysis/ground_truth_utterances.jsonl') if r['dataset']=='libricss'}
    metrics=[];records=[];actions=[];signature=None;raw_seconds=0.
    for i,c in enumerate(cases):
        outputs={};costs={};memory={};runs={}
        for recipe,folder in ROOTS.items():
            root=Path('results/metrics')/folder/f'case_{i:02d}'
            run=json.loads((root/'run.json').read_text());asr=json.loads((root/'asr.json').read_text())
            if json.loads((root/'input_case.json').read_text())!=c:raise ValueError('Cohort mismatch')
            actual_signature=tuple(asr[k] for k in ('checkpoint_sha256','local_revision','device','compute_type','beam_size','normalization'))
            if signature is None:signature=actual_signature
            if actual_signature!=signature:raise ValueError('ASR settings mismatch')
            if recipe=='released':
                raw=asr['outputs']['raw_channel_0'];refs=asr['references']
                outputs['raw']=raw;costs['raw']=raw['asr_seconds'];memory['raw']=None
                raw_seconds+=costs['raw']
            elif asr['outputs']['raw_channel_0']['hypotheses']!=raw['hypotheses']:
                raise ValueError('Repeated raw ASR differs; investigate before paired comparison')
            outputs[recipe]=asr['outputs']['arraydps_3ch'];runs[recipe]=run
            costs[recipe]=run['preprocessing_seconds']+run['measurements'][0]['sampling_and_postfilter_seconds']+outputs[recipe]['asr_seconds']
            memory[recipe]=run['measurements'][0]['peak_gpu_memory_bytes']
        mv=json.loads((Path('results/metrics/mvdr_oracle_pilot')/f'case_{i:02d}/result.json').read_text())
        if mv['asr_sha256']!=signature[0]:raise ValueError('MVDR ASR checkpoint mismatch')
        for n in (2,4,7):
            output=mv['outputs'][f'oracle_cacgmm_mvdr_{n}ch'];key=f'mvdr{n}'
            # measured_processing_seconds already includes ASR.
            outputs[key]=output;costs[key]=output['measured_processing_seconds']+mv['shared_audio_read_seconds'];memory[key]=None
        raw_ok=np.array([phrase_matches(raw,u['text'],u['start']-c['start'],u['end']-c['start'],.5)['timed_phrase_correct'] for u in c['utterances']])
        ordered=[refs[u['speaker']] for u in sorted(c['utterances'],key=lambda x:x['start'])]
        for name,output in outputs.items():
            success=[]
            for k,u in enumerate(c['utterances']):
                match=phrase_matches(output,u['text'],u['start']-c['start'],u['end']-c['start'],.5)
                ok=match['timed_phrase_correct'];success.append(ok)
                records.append(dict(conditions[u['utterance_id']],case=i,action=name,
                    channel_subset=[0] if name=='raw' else list(range(int(name[-1]))) if name.startswith('mvdr') else [0,1,2],
                    baseline_prediction=output['hypotheses'],recovery_action=name,
                    raw_timed_phrase_correct=bool(raw_ok[k]),timed_phrase_correct=ok,
                    recovery_success=bool(ok and not raw_ok[k]),damaged_previously_correct=bool(raw_ok[k] and not ok),
                    speaker_level_miss=None,speaker_confusion=None,utterance_level_miss=None,
                    false_acoustic_recovery=None,asr_error=None,compute_cost_FLOPs=None,
                    runtime=costs[name],prediction_status='completed_segment_ASR_only',
                    runtime_seconds=costs[name],runtime_unit='Whole two-utterance segment; do not sum repeated per-utterance cost',
                    oracle_boundaries=True,oracle_source_count=True,oracle_activity=name.startswith('mvdr'),
                    experiment_profile='Exploratory recipe sensitivity and lexical recovery only',**{k:v for k,v in match.items() if k!='timed_phrase_correct'}))
            success=np.asarray(success);gain=int((success & ~raw_ok).sum());damage=int((raw_ok & ~success).sum())
            score=output['cpwer'];orc=dataclasses.asdict(orc_word_error_rate(ordered,output['hypotheses']))
            metrics.append(dict(case=i,action=name,duration=c['duration'],reference_words=score['length'],
                cp_errors=score['errors'],cpWER=score['error_rate'],orc_errors=orc['errors'],orcWER=orc['error_rate'],
                seconds=costs[name],peak_gpu_bytes=memory[name],gain=gain,damage=damage,
                correct=int(success.sum()),independent_parent='libricss:session0'))
            if name!='raw':actions.append(dict(case=i,action=name,seconds=costs[name],gain=gain,damage=damage))
    df=pd.DataFrame(metrics);ur=pd.DataFrame(records)
    aggregate=[]
    for name in LABELS:
        g=df[df.action==name]
        aggregate.append(dict(action=name,cases=len(g),reference_words=int(g.reference_words.sum()),
            cpWER=float(g.cp_errors.sum()/g.reference_words.sum()),orcWER=float(g.orc_errors.sum()/g.reference_words.sum()),
            warm_processing_RTF=float(g.seconds.sum()/g.duration.sum()),new_correct=int(g.gain.sum()),lost_correct=int(g.damage.sum()),
            timed_phrase_correct=int(g.correct.sum()),peak_gpu_GiB=None if g.peak_gpu_bytes.isna().all() else float(g.peak_gpu_bytes.max()/2**30),
            CI=None,independent_clusters=1))
    matrix=ur.pivot(index=['case','utterance_id'],columns='action',values='timed_phrase_correct').reindex(columns=LABELS)
    missing=~matrix.raw.to_numpy();recovered=matrix.drop(columns='raw').to_numpy() & missing[:,None]
    union=int(recovered.any(1).sum());best=int(recovered.sum(0).max())
    budgets=json.loads(Path('configs/recovery_pilot_analysis.json').read_text())['budgets_seconds']
    policies=[];random_runs=[]
    old_actions=read_jsonl('results/recovery_oracle/pilot_segment_actions.jsonl')
    old_summary=json.loads(Path('results/recovery_oracle/pilot_summary.json').read_text())
    quality={(r['case'],r['action']):r['quality'] for r in old_actions if r['quality'] is not None}
    uncertainty={r['case']:r['uncertainty'] for r in old_actions}
    quality_seconds=old_summary['channel_quality_measured_seconds']
    policy_cfg=json.loads(Path('configs/recipe_recovery_policies.json').read_text())
    confidence_order=sorted(range(10),key=lambda case:-(uncertainty[case] if uncertainty[case] is not None else float('inf')))
    choices=list(LABELS)[1:]
    random_specs=[]
    for seed in policy_cfg['random_seeds']:
        rng=np.random.default_rng(seed);order=rng.permutation(10).tolist()
        selection={i:choices[int(rng.integers(len(choices)))] for i in range(10)}
        random_specs.append((seed,order,selection))
    for budget in budgets:
        selected=budget_oracle(actions,budget)
        safe=budget_oracle(actions,budget,no_damage=True)
        fixed=[];trigger=[]
        for name in list(LABELS)[1:]:
            pool=[x for x in actions if x['action']==name]
            fixed.append(prefix_policy(pool,budget,list(range(10)),lambda choices:choices[0]))
            trigger.append(budget_oracle(pool,budget))
        extra=[('Fixed full-channel',prefix_policy(actions,budget,list(range(10)),lambda pool:next(r for r in pool if r['action']=='mvdr7'))),
               ('Confidence',prefix_policy(actions,budget,confidence_order,lambda pool:next(r for r in pool if r['action']=='mvdr7'))),
               ('Channel quality',prefix_policy(actions,max(0,budget-quality_seconds),list(range(10)),
                   lambda pool:max((r for r in pool if r['action'].startswith('mvdr')),key=lambda r:quality[r['case'],f"oracle_cacgmm_mvdr_{r['action'][-1]}ch"])) if budget>=quality_seconds else [])]
        for label,items in [('Dynamic oracle',selected),('No-phrase-damage oracle',safe),
                            ('Best fixed prefix',max(fixed,key=lambda seq:sum(r['gain'] for r in seq))),
                            ('Fixed-action oracle trigger',max(trigger,key=lambda seq:sum(r['gain'] for r in seq)))]+extra:
            policies.append(dict(policy=label,budget_seconds=budget,gain=sum(r['gain'] for r in items),
                damage=sum(r['damage'] for r in items),seconds=sum(r['seconds'] for r in items)+(quality_seconds if label=='Channel quality' and budget>=quality_seconds else 0.),selected=items))
        for seed,order,selection in random_specs:
            items=prefix_policy(actions,budget,order,lambda pool:next(r for r in pool if r['action']==selection[r['case']]))
            random_runs.append(dict(seed=seed,budget_seconds=budget,gain=sum(r['gain'] for r in items),
                damage=sum(r['damage'] for r in items),seconds=sum(r['seconds'] for r in items),selected=items))
    paired=[]
    released=df[df.action=='released'].set_index('case')
    for recipe in ('paper_parameters','paper_c2'):
        candidate=df[df.action==recipe].set_index('case')
        delta=candidate.cpWER-released.cpWER
        paired.append(dict(recipe=recipe,improved=int((delta<0).sum()),worsened=int((delta>0).sum()),tied=int((delta==0).sum())))
    summary=dict(status='completed_restricted_development_recipe_comparison',aggregate=aggregate,
        paired_cpWER_vs_released=paired,utterances=20,action_records=len(records),unique_recoveries={name:int((recovered[:,k] & (recovered.sum(1)==1)).sum()) for k,name in enumerate(list(LABELS)[1:])},
        candidates=int(missing.sum()),union_new=union,best_fixed_new=best,unrestricted_oracle_gap=union-best,
        shared_raw_asr_seconds=raw_seconds,channel_quality_seconds=quality_seconds,
        random_policy_seed_count=len(random_specs),ASR_signature=signature,policies=policies,
        configurations={n:digest('configs/'+n+'.json') for n in ('arraydps_paper_parameters_comparison','arraydps_paper_c2_comparison','recipe_recovery_policies')},
        scope='Three recipes of one ArrayDPS model, not three models; oracle MVDR has additional activity GT; no full-paper or speaker-recovery claim',
        limitations=['One parent session, no session CI','Oracle segments/count; no candidate detector',
            'Paper C.2 contradictions resolved explicitly; original FCP stabilizers retained',
            'Several settings change together, so no single-mechanism attribution',
            'ASR/timed phrase damage is not adjudicated acoustic hallucination',
            'Measured warm processing, not FLOPs or complete end-to-end latency'])
    out=Path('results/metrics/arraydps_recipe_comparison');out.mkdir(exist_ok=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    write_jsonl('results/failure_analysis/recipe_timed_phrase_records.jsonl',records)
    write_jsonl('results/recovery_oracle/recipe_segment_actions.jsonl',actions)
    write_jsonl('results/recovery_oracle/recipe_budget_results.jsonl',policies)
    write_jsonl('results/recovery_oracle/recipe_random_results.jsonl',random_runs)
    df.to_csv('results/tables/arraydps_recipe_metrics.csv',index=False)
    # Paired segments and corpus-weighted aggregate, same four ASR conditions.
    fig,axes=plt.subplots(2,2,figsize=(7.05,4.5),gridspec_kw={'height_ratios':[1.05,1.]})
    names=list(LABELS)[:4];colors=['#777777','#0072B2','#E69F00','#009E73']
    for column,metric in enumerate(['cpWER','orcWER']):
        ax=axes[0,column];aggregate_ax=axes[1,column]
        pivot=df[df.action.isin(names)].pivot(index='case',columns='action',values=metric)[names]
        for _,row in pivot.iterrows():ax.plot(range(4),100*row.to_numpy(),color='#B0BEC5',alpha=.65,lw=.6,zorder=1)
        outlier=pivot.stack().idxmax();value=100*pivot.loc[outlier]
        ax.annotate(f'Case {outlier[0]}: {value:.1f}%',(names.index(outlier[1]),value),xytext=(5,-12),textcoords='offset points',fontsize=7)
        for j,name in enumerate(names):
            value=100*next(r[metric] for r in aggregate if r['action']==name)
            aggregate_ax.bar(j,value,width=.58,color=colors[j],edgecolor='white')
            aggregate_ax.text(j,value+3,f'{value:.1f}',ha='center',fontsize=7)
        ax.set(xticks=range(4),xticklabels=[],ylabel=f'Per-segment {metric} (%)',ylim=(0,max(100,100*pivot.to_numpy().max()*1.12)))
        aggregate_ax.set(xticks=range(4),xticklabels=['Raw','Released','Paper\nparams','Qualified\nC.2'],ylabel=f'Pooled {metric} (%)',xlabel='Inference condition',ylim=(0,150))
        for axis in (ax,aggregate_ax):axis.grid(axis='y',alpha=.17)
    fig.tight_layout()
    save(fig,'arraydps_recipe_sensitivity','ASR sensitivity on ten frozen LibriCSS development segments (20 utterances, one parent session). Top: paired per-segment errors, including the907.7% insertion-heavy outlier without clipping. Bottom: pooled word-error counts divided by total reference words, on a separate labeled scale. The original EMA prior and400steps are shared. Paper params changes four settings; qualified C.2 also changes guidance and explicitly resolves paper ambiguities. These are not original-benchmark reproductions. Raw transcripts match across runs. No independent-session confidence interval is available.',df[df.action.isin(names)])
    fig,ax=plt.subplots(figsize=(7.05,2.5));cm=ListedColormap(['#ECEFF1','#0072B2'])
    mesh=ax.pcolormesh(np.arange(21),np.arange(8),matrix.to_numpy().T.astype(int),cmap=cm,norm=BoundaryNorm([-.5,.5,1.5],2),rasterized=False)
    ax.invert_yaxis();ax.set(yticks=np.arange(7)+.5,yticklabels=list(LABELS.values()),xticks=np.arange(20)+.5,xticklabels=[f'{i}.{j%2}' for j,(i,_) in enumerate(matrix.index)],xlabel='Segment.reference utterance')
    cb=fig.colorbar(mesh,ax=ax,ticks=[0,1],fraction=.025);cb.solids.set_rasterized(False);cb.ax.set_yticklabels(['Incorrect','Correct'])
    fig.tight_layout()
    save(fig,'recipe_recovery_success_matrix','Expanded development-only timed-phrase success matrix. Correct means the full normalized GT phrase appears in one ASR stream with both endpoints within 0.5 seconds. Three rows are recipes of the same ArrayDPS model, not distinct baseline architectures. Oracle MVDR2/4/7 additionally uses GT activity and is not a fair trained-model ranking. Speaker discovery, session identity, acoustic hallucinations and generalization are not evaluated.',ur)
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.7));pf=pd.DataFrame(policies)
    main_policies=['Dynamic oracle','No-phrase-damage oracle','Best fixed prefix','Fixed-action oracle trigger']
    for color,marker,style,label in zip(['#0072B2','#009E73','#D55E00','#CC79A7'],['o','s','^','D'],['-','--','-',':'],main_policies):
        g=pf[pf.policy==label]
        axes[0].plot(g.budget_seconds,100*g.gain/missing.sum(),marker=marker,linestyle=style,markersize=4,markerfacecolor='white',label=label,color=color)
        axes[1].plot(g.budget_seconds,g.damage,marker=marker,linestyle=style,markersize=4,markerfacecolor='white',label=label,color=color)
    axes[0].set(ylabel='New timed-phrase recall (%)',ylim=(0,105));axes[1].set(ylabel='Previously correct\nphrases lost (of 5)',ylim=(-.06,1.3),yticks=[0,1])
    for ax in axes:ax.set(xlabel='Additional warm-processing budget (s)',xlim=(0,80));ax.grid(alpha=.17)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,frameon=False,fontsize=6.5,loc='upper center',bbox_to_anchor=(.5,1.03))
    fig.tight_layout(rect=(0,0,1,.91))
    save(fig,'recipe_recovery_compute_damage','Restricted oracle analysis after adding two ArrayDPS recipe conditions to the existing actions. Every action costs one complete two-utterance segment, including measured preprocessing/separation and CPU ASR. Fixed-prefix envelopes and fixed-action oracle triggers distinguish processing selection from action choice. The dynamic oracle is an exact multiple-choice budget optimization with a second minimum-cost solve. Curves display budgets up to80s; the CSV retains all budgets. Shared raw ASR, realistic candidate detection, cold loads and scoring are outside the additional cost. This is not a deployable scheduler or acoustic-artifact risk estimate.',pf.drop(columns=['selected']))
    random_frame=pd.DataFrame(random_runs)
    fig,ax=plt.subplots(figsize=(7.05,3.1));policy_points=[]
    for color,marker,label in zip(['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00'],['o','s','^','D','v'],
            ['Dynamic oracle','Best fixed prefix','Fixed full-channel','Confidence','Channel quality']):
        g=pf[pf.policy==label];ax.plot(g.budget_seconds,100*g.gain/missing.sum(),marker=marker,markersize=3,label=label,color=color)
        policy_points.extend(dict(policy=label,budget_seconds=r.budget_seconds,mean_recall=r.gain/missing.sum(),p05=None,p95=None) for r in g.itertuples())
    statistics=[]
    for budget,g in random_frame.groupby('budget_seconds'):
        recall=g.gain.to_numpy()/missing.sum()
        statistics.append(dict(policy='Random (50 seeds)',budget_seconds=budget,mean_recall=float(recall.mean()),p05=float(np.quantile(recall,.05)),p95=float(np.quantile(recall,.95))))
    random_summary=pd.DataFrame(statistics);policy_points+=statistics
    ax.fill_between(random_summary.budget_seconds,100*random_summary.p05,100*random_summary.p95,color='#777777',alpha=.13)
    ax.plot(random_summary.budget_seconds,100*random_summary.mean_recall,'--',color='#555555',label='Random: mean, 5–95% seeds')
    ax.set(xlabel='Additional warm-processing budget (s)',ylabel='New timed-phrase recall (%)',xlim=(0,80),ylim=(0,105));ax.grid(alpha=.17)
    ax.legend(ncol=3,frameon=False,fontsize=6.8,loc='lower left',bbox_to_anchor=(0,1.01),columnspacing=.8,handlelength=1.5)
    fig.tight_layout()
    save(fig,'recipe_policy_comparison','Six restricted policy comparisons on actual measured actions. Full-channel/confidence use the fixed seven-channel oracle MVDR action. Channel quality chooses among2/4/7-channel MVDR using raw inverse spectral flatness and charges its measured feature overhead. Random chooses a random order and one action per segment, using50prespecified seeds; shading is the5th–95th percentile across those policy seeds, NOT a population confidence interval. The best fixed prefix is post-hoc and the dynamic oracle uses GT. Each condition shares the same raw ASR cost, reported separately. Oracle candidate segmentation and activity prevent deployment or seven-model claims.',pd.DataFrame(policy_points))
    print(json.dumps({k:v for k,v in summary.items() if k!='policies'},indent=2))


if __name__=='__main__':main()
