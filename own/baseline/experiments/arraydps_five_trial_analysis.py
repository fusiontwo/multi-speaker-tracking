"""Fixed five-sample ArrayDPS statistics and GT-free A-ML selection diagnostic."""
from pathlib import Path
import dataclasses
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from meeteval.wer.wer.orc import orc_word_error_rate
from evaluation.io import read_jsonl,write_jsonl,digest
from experiments.recovery_pilot_analysis import phrase_matches
from experiments.figures import plt,save

ROOT=Path('results/metrics/arraydps_five_trials')


def main():
    protocol=json.loads((ROOT/'protocol.json').read_text());cases=protocol['cases']
    conditions={r['utterance_id']:r for r in read_jsonl('results/failure_analysis/ground_truth_utterances.jsonl') if r['dataset']=='libricss'}
    metrics=[];records=[];selections=[]
    for i,c in enumerate(cases):
        folder=ROOT/f'case_{i:02d}';result=json.loads((folder/'five_trial_asr.json').read_text())
        selection=json.loads((folder/'selection.json').read_text())
        if result['selection_sha256']!=digest(folder/'selection.json'):raise ValueError('Selection changed')
        if selection['protocol_sha256']!=digest(ROOT/'protocol.json'):raise ValueError('Protocol changed')
        selected=int(np.argmax(selection['mixture_snr_db']))
        if selected!=result['selected_trial']:raise ValueError('Selection is not mixture-only argmax')
        raw=result['raw_output'];outputs=result['outputs'];refs=result['references']
        # This oracle is computed AFTER inference. It is a lexical evaluation
        # upper bound, not the paper's SDR-based A-Max (no aligned clean target).
        lexical_oracle=min(range(5),key=lambda t:outputs[t]['cpwer']['errors'])
        mapping={'raw':raw,**{f'seed_{t}':out for t,out in enumerate(outputs)},
                 'mixture_ML':outputs[selected],'lexical_oracle':outputs[lexical_oracle]}
        raw_ok=[phrase_matches(raw,u['text'],u['start']-c['start'],u['end']-c['start'],.5)['timed_phrase_correct'] for u in c['utterances']]
        current_run=json.loads((folder/'run.json').read_text())
        old_run=json.loads(Path(selection['source_trials'][0]['source_run']).read_text())
        preprocessing=old_run['preprocessing_seconds']+current_run['preprocessing_seconds']
        for action,output in mapping.items():
            trial=None if action=='raw' else selected if action=='mixture_ML' else lexical_oracle if action=='lexical_oracle' else int(action[-1])
            sampling=0. if action=='raw' else result['generation_total_seconds'] if action in ('mixture_ML','lexical_oracle') else selection['source_trials'][trial]['sampling_seconds']
            ordered=[refs[u['speaker']] for u in sorted(c['utterances'],key=lambda x:x['start'])]
            orc=dataclasses.asdict(orc_word_error_rate(ordered,output['hypotheses']))
            success=[]
            for k,u in enumerate(c['utterances']):
                match=phrase_matches(output,u['text'],u['start']-c['start'],u['end']-c['start'],.5)
                success.append(match['timed_phrase_correct'])
                records.append(dict(conditions[u['utterance_id']],case=i,action=action,trial=trial,
                    raw_timed_phrase_correct=bool(raw_ok[k]),**match,
                    recovery_success=bool(success[-1] and not raw_ok[k]),
                    damaged_previously_correct=bool(raw_ok[k] and not success[-1]),
                    baseline_prediction=output['hypotheses'],channel_subset=[0] if action=='raw' else [0,1,2],
                    speaker_miss=None,speaker_confusion=None,false_acoustic_recovery=None,
                    compute_cost_FLOPs=None,oracle_boundaries=True,oracle_source_count=True,
                    oracle_selection=action=='lexical_oracle',
                    selected_by_mixture_only=action=='mixture_ML',
                    sampling_seconds=sampling,selected_output_asr_seconds=output['asr_seconds'],
                    cost_unit='Whole two-utterance segment; count once per action/case'))
            gain=sum(ok and not base for ok,base in zip(success,raw_ok));damage=sum(base and not ok for ok,base in zip(success,raw_ok))
            metrics.append(dict(case=i,action=action,trial=trial,cp_errors=output['cpwer']['errors'],
                orc_errors=orc['errors'],reference_words=output['cpwer']['length'],
                cpWER=output['cpwer']['error_rate'],orcWER=orc['error_rate'],
                mixture_snr_db=None if trial is None else selection['mixture_snr_db'][trial],
                correct=sum(success),gain=gain,damage=damage,sampling_seconds=sampling,
                selected_output_asr_seconds=output['asr_seconds'],
                peak_gpu_bytes=None if action=='raw' else max(x['peak_gpu_allocated_bytes'] for x in selection['source_trials']) if action in ('mixture_ML','lexical_oracle') else selection['source_trials'][trial]['peak_gpu_allocated_bytes'],
                actual_two_invocation_preprocessing_seconds=preprocessing,
                duration=c['duration'],source_sha256=digest(folder/'five_trial_asr.json')))
        errors=np.array([o['cpwer']['error_rate'] for o in outputs])
        correlation=None if np.ptp(errors)==0 else float(spearmanr(selection['mixture_snr_db'],errors).statistic)
        selections.append(dict(case=i,selected_trial=selected,lexical_oracle_trial=lexical_oracle,
            selected_cpWER=float(errors[selected]),lexical_oracle_cpWER=float(errors.min()),
            selected_cpWER_regret=float(errors[selected]-errors.min()),
            within_case_spearman_snr_cpWER=correlation,selection_timestamp_ns=selection['selection_timestamp_ns']))
    df=pd.DataFrame(metrics);aggregate=[]
    for action,g in df.groupby('action',sort=False):
        aggregate.append(dict(action=action,cases=len(g),reference_words=int(g.reference_words.sum()),
            cpWER=float(g.cp_errors.sum()/g.reference_words.sum()),orcWER=float(g.orc_errors.sum()/g.reference_words.sum()),
            correct=int(g.correct.sum()),new_correct=int(g.gain.sum()),lost_correct=int(g.damage.sum()),
            sampling_seconds=float(g.sampling_seconds.sum()),selected_output_asr_seconds=float(g.selected_output_asr_seconds.sum()),
            peak_gpu_GiB=None if g.peak_gpu_bytes.isna().all() else float(g.peak_gpu_bytes.max()/2**30),
            measured_sampling_plus_asr_RTF=float((g.sampling_seconds.sum()+g.selected_output_asr_seconds.sum())/g.duration.sum())))
    trials=[x for x in aggregate if x['action'].startswith('seed_')]
    trial_summary={metric:dict(mean=float(np.mean([r[metric] for r in trials])),sample_std=float(np.std([r[metric] for r in trials],ddof=1)),
                              values=[r[metric] for r in trials]) for metric in ('cpWER','orcWER','correct','new_correct','lost_correct')}
    # Sec.4.2 describes within-mixture five-sample statistics, averaged over
    # mixtures. This is distinct from SD across corpus-pooled seed replicas.
    # The paper does not specify ddof; retain both conventions explicitly.
    within_mixture=[]
    for case,g in df[df.action.str.startswith('seed_')].groupby('case'):
        assert len(g)==5
        for metric in ('cpWER','orcWER'):
            within_mixture.append(dict(case=int(case),metric=metric,samples=len(g),
                mean=float(g[metric].mean()),std_ddof0=float(g[metric].std(ddof=0)),
                std_ddof1=float(g[metric].std(ddof=1))))
    within_df=pd.DataFrame(within_mixture)
    within_aggregate={metric:dict(mean_of_case_means=float(g['mean'].mean()),
        mean_of_case_std_ddof0=float(g.std_ddof0.mean()),
        mean_of_case_std_ddof1=float(g.std_ddof1.mean())) for metric,g in within_df.groupby('metric')}
    summary=dict(status='completed_five_fixed_samples_and_mixture_ML_cross_dataset_diagnostic',
        cases=len(cases),trials_per_case=5,new_sampling_trials=40,total_sampling_trials=50,
        utterances=20,utterance_action_records=len(records),independent_parent_sessions=1,
        aggregate=aggregate,seed_summary=trial_summary,selections=selections,
        within_mixture_five_sample_aggregation=within_aggregate,
        aggregation_note='Sec.4.2 averages within-mixture statistics; both ddof conventions retained because unspecified. These are lexical diagnostic metrics, not paper SDR/SI-SDR. Corpus-pooled seed SD is a separate statistic.',
        selected_not_lexical_best=sum(r['selected_cpWER_regret']>0 for r in selections),
        confidence_interval=None,uncertainty_note='Sample SD across 5 algorithm seeds, not a population confidence interval; one parent session',
        protocol_sha256=digest(ROOT/'protocol.json'),code_sha256=digest(__file__),
        runtime_scope='All five generations charged for ML plus selected ASR. Selector I/O/timing, model loads, candidate detection excluded; evaluation ASR of other four outputs excluded. CPU ASR overlaps GPU sampling; not isolated latency.',
        limitations=['Released-code effective settings retained; not SMS-WSJ reproduction',
                     'GT two-speaker candidate boundaries/count; no independent speaker-recovery claim',
                     'A-Max SDR unavailable without aligned clean sources; lexical oracle is different',
                     'The five seeds are the same fixed corpus replicas; no test-set generalization inference'])
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    write_jsonl('results/failure_analysis/arraydps_five_trial_records.jsonl',records)
    df.to_csv('results/tables/arraydps_five_trial_metrics.csv',index=False)
    pd.DataFrame(selections).to_csv('results/tables/arraydps_mixture_selection.csv',index=False)
    within_df.to_csv('results/tables/arraydps_within_mixture_seed_statistics.csv',index=False)
    names=['raw']+[f'seed_{t}' for t in range(5)]+['mixture_ML','lexical_oracle']
    labels=['Raw','1','2','3','4','5','ML','Oracle']
    colors=['#777777']+['#56B4E9']*5+['#0072B2','#CC79A7']
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.95))
    for ax,metric in zip(axes,['cpWER','orcWER']):
        values=[100*next(r[metric] for r in aggregate if r['action']==name) for name in names]
        ax.bar(range(len(names)),values,color=colors,width=.68,edgecolor='white')
        for j,v in enumerate(values):ax.text(j,v+2,f'{v:.1f}',ha='center',fontsize=6.5)
        ax.axhline(100*trial_summary[metric]['mean'],color='#333333',linestyle='--',lw=.8,label='Five-seed mean')
        ax.set(xticks=range(len(names)),xticklabels=labels,ylabel=f'Pooled {metric} (%)',
               xlabel='Raw / fixed sample / selector',ylim=(0,max(values)*1.18))
        ax.grid(axis='y',alpha=.16)
    axes[0].legend(frameon=False,fontsize=7);fig.tight_layout()
    save(fig,'arraydps_five_sample_selection',
        'Five fixed 400-step samples for each of ten LibriCSS development segments (20 utterances, 228 reference words, one parent session). Seeds 1–5 denote RNG seeds 2026–2030; seed 1 reuses the preserved original output. Mixture ML selects the highest exact FCP reference-channel reconstruction SNR before new ASR scoring. Lexical oracle minimizes segment cpWER using evaluation labels and is NOT the paper\'s SDR A-Max. All five generations are required by either selector. Bars are pooled measured error counts; the dashed line is the five-seed mean, not a confidence limit. Original-benchmark replication is not claimed.',pd.DataFrame(aggregate))
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.85))
    sd=pd.DataFrame(selections)
    for _,g in df[df.action.str.startswith('seed_')].groupby('case'):
        axes[0].plot(g.mixture_snr_db-g.mixture_snr_db.mean(),100*(g.cpWER-g.cpWER.mean()),
                     '.',color='#777777',alpha=.65,markersize=5)
    axes[0].axhline(0,color='#BBBBBB',lw=.8);axes[0].axvline(0,color='#BBBBBB',lw=.8)
    axes[0].set_yscale('symlog',linthresh=50)
    axes[0].set_yticks([-200,-50,0,50,200,600],labels=['−200','−50','0','50','200','600'])
    axes[0].set(xlabel='Mixture-SNR deviation (dB)',ylabel='cpWER deviation (pp; symlog)')
    axes[1].bar(sd.case,100*sd.selected_cpWER_regret,color='#D55E00',width=.65)
    axes[1].set(xticks=range(10),xlabel='Fixed development segment',ylabel='Mixture-ML cpWER regret (pp)',ylim=(0,max(1,100*sd.selected_cpWER_regret.max()*1.15)))
    for row in sd.itertuples():
        if row.selected_cpWER_regret>0:axes[1].text(row.case,100*row.selected_cpWER_regret+.8,f'{100*row.selected_cpWER_regret:.1f}',ha='center',fontsize=7)
    for ax in axes:ax.grid(axis='y',alpha=.16)
    fig.tight_layout()
    save(fig,'arraydps_mixture_selector_regret',
        'Reconstruction consistency and lexical fidelity under repeated sampling. Left: all 50 measured samples, centered within their segment to avoid comparing absolute SNR across different mixtures; symmetric-log y scale is linear within ±50 percentage points, with all outliers retained. Right: cpWER of the mixture-SNR-selected sample minus the lowest observed cpWER among five samples in that segment. The latter uses evaluation labels only as an upper-bound diagnostic. Zero regret indicates a tie or the best lexical sample. This ten-segment development analysis neither identifies acoustic hallucination nor establishes generalization.',df[df.action.str.startswith('seed_')].merge(sd,on='case',suffixes=('','_selection')))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
