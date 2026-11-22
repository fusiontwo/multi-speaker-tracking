"""Measured local-loss comparison, clustered failure strata and activity oracle."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest, read_jsonl, write_jsonl
from experiments.figures import plt, save
from experiments.spatial_channel_uncertainty import paired_rates
from .beyond_der_local import PLAN, ROOT

LABELS = {'baseline':'Decoupled loss', 'hybrid_alpha1':r'Hybrid $\alpha=1$', 'hybrid_alpha2':r'Hybrid $\alpha=2$'}
COLORS = {'baseline':'#656D78','hybrid_alpha1':'#0072B2','hybrid_alpha2':'#D55E00'}
MARKERS = {'baseline':'o','hybrid_alpha1':'s','hybrid_alpha2':'^'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profiles',nargs='+',default=['baseline','hybrid_alpha1','hybrid_alpha2'])
    args = parser.parse_args()
    profiles = args.profiles
    if profiles not in [['baseline','hybrid_alpha1'],['baseline','hybrid_alpha1','hybrid_alpha2']]:
        raise ValueError('Use the frozen paired or three-objective comparison')
    tag = 'pair' if len(profiles)==2 else 'triple'
    output = ROOT/('analysis_'+tag)
    output.mkdir(parents=True,exist_ok=True)
    plan = json.loads(PLAN.read_text())
    metric_rows, utterance_rows, evidence = [], [], {}
    for profile in profiles:
        for cohort in plan['cohorts']:
            source = ROOT/profile/cohort['dataset']
            complete = json.loads((source/'completion.json').read_text())
            if complete['sessions'] != cohort['sessions']:
                raise ValueError('Incomplete inference cohort')
            for name in ['metrics','utterances']:
                if digest(source/(name+'.jsonl')) != complete[name+'_sha256']:
                    raise ValueError('Changed evaluation data')
            metric_rows += read_jsonl(source/'metrics.jsonl')
            utterance_rows += read_jsonl(source/'utterances.jsonl')
            evidence[str(source/'completion.json')] = digest(source/'completion.json')
    metrics, utterances = pd.DataFrame(metric_rows), pd.DataFrame(utterance_rows)
    datasets = [c['dataset'] for c in plan['cohorts']]
    summaries, strata, comparisons = [], [], []
    for dataset in datasets:
        ds_metrics = metrics[metrics.dataset==dataset]
        ds_utts = utterances[utterances.dataset==dataset]
        parents = sorted(ds_metrics.leakage_group.unique())
        for profile in profiles:
            m = ds_metrics[ds_metrics.profile==profile].copy()
            m['error_seconds'] = m[['miss_seconds','false_alarm_seconds','confusion_seconds']].sum(axis=1)
            m['JER_numerator'] = m.JER*m.reference_count
            m['recordings'] = 1
            grouped = m.groupby('leakage_group').sum(numeric_only=True).reindex(parents,fill_value=0)
            summary = dict(dataset=dataset,profile=profile,sessions=len(m),independent_clusters=len(parents),
                DER_MI_FA_CF=paired_rates(grouped[['error_seconds','miss_seconds','false_alarm_seconds','confusion_seconds']],grouped.reference_speaker_seconds),
                JER=paired_rates(grouped[['JER_numerator']],grouped.reference_count),
                first_stop_count_MAE=paired_rates(grouped[['first_stop_count_absolute_error']],grouped.recordings),
                audio_seconds=float(m.audio_seconds.sum()),runtime_seconds=float(m.runtime_seconds.sum()),
                measured_inference_rtf=float(m.runtime_seconds.sum()/m.audio_seconds.sum()),
                cost_scope='Audio read, feature extraction, model forward and threshold decoding; excludes model load, GT scoring and output serialization',
                peak_gpu_allocated_bytes=int(m.peak_gpu_allocated_bytes.max()),
                all_gpu_costs_uncontended=bool(m.uncontended_gpu_measurement.all()))
            summaries.append(summary)
            u = ds_utts[ds_utts.profile==profile]
            s = u.drop_duplicates(['session','ground_truth_speaker'])
            requests = [
                ('speaker_duration',s,pd.cut(s.speaker_total_speaking_duration,[0,10,30,60,120,300,np.inf],include_lowest=True),
                 ['speaker_level_miss','paper_missed_speaker'],'speaker-recording'),
                ('overlap_ratio',u,pd.cut(u.overlap_ratio,[-1e-12,0,.25,.5,.75,1],include_lowest=True),
                 ['utterance_level_miss','overlap_induced_miss','speaker_confusion'],'utterance'),
                ('utterance_duration',u,pd.cut(u.duration,[0,.5,1,2,5,10,np.inf],include_lowest=True),
                 ['utterance_level_miss','overlap_induced_miss','speaker_confusion'],'utterance'),
                ('concurrent_speaker_count',u,u.concurrent_speaker_count,
                 ['utterance_level_miss','overlap_induced_miss','speaker_confusion'],'utterance'),
                ('first_appearance',u,u.first_appearance,
                 ['utterance_level_miss','overlap_induced_miss','speaker_confusion'],'utterance')]
            for variable, frame, bins, fields, unit in requests:
                for label, g in frame.groupby(bins,observed=True):
                    totals=g.assign(n=1).groupby('leakage_group')[fields+['n']].sum().reindex(parents,fill_value=0)
                    rates=paired_rates(totals[fields],totals.n)
                    strata.append(dict(dataset=dataset,profile=profile,variable=variable,bin=str(label),unit=unit,
                        samples=len(g),contributing_clusters=g.leakage_group.nunique(),bootstrap_population=len(parents),
                        fields=fields,rates=rates))
        # Identical utterances must exist in every model, including all failures.
        matrix = ds_utts.pivot(index=['session','utterance_id'],columns='profile',values='mapped_activity_recall').reindex(columns=profiles)
        if matrix.isna().any().any():
            raise ValueError('Missing matched utterance predictions')
        success = matrix >= plan['thresholds']['recovered_activity']
        initial_miss = matrix.baseline < plan['thresholds']['utterance_miss']
        initial_correct = success.baseline
        success.to_csv(output/f'{dataset}_per_utterance_activity_success.csv')
        matrix.to_csv(output/f'{dataset}_per_utterance_activity_recall.csv')
        missed_success = success.loc[initial_miss]
        actions = [p for p in profiles if p!='baseline']
        union = missed_success[actions].any(axis=1)
        best = max(int(missed_success[p].sum()) for p in actions)
        comparison = dict(dataset=dataset,utterances=len(matrix),initial_misses=int(initial_miss.sum()),
            previously_covered=int(initial_correct.sum()),oracle_activity_recovered=int(union.sum()),
            observed_best_fixed_recovered=best,oracle_gap=int(union.sum())-best,
            actions=[dict(profile=p,recovered=int(missed_success[p].sum()),
                unique_recovered=int((missed_success[p] & (missed_success[actions].sum(axis=1)==1)).sum()),
                damaged_prior_coverage=int((initial_correct & ~success[p]).sum())) for p in actions],
            identity_policy='Each independent diarizer is globally mapped to GT in its own session; analysis-only association',
            ASR_success=None,false_acoustic_recovery=None,deployable_policy=False)
        comparisons.append(comparison)
        action_rows=[]
        for (session, uid), values in matrix.iterrows():
            for p in actions:
                action_rows.append(dict(dataset=dataset,session=session,utterance_id=uid,action=p,
                    initial_miss=bool(values.baseline<.05),initial_recall=float(values.baseline),after_recall=float(values[p]),
                    recovered_activity=bool(values.baseline<.05 and values[p]>=.5),
                    damaged_prior_coverage=bool(values.baseline>=.5 and values[p]<.5),ASR_error=None,false_recovery=None))
        write_jsonl(output/f'{dataset}_recovery_damage.jsonl',action_rows)
    write_jsonl(output/'failure_conditions.jsonl',strata)
    metrics.to_csv(output/'session_metrics.csv',index=False)
    summary=dict(status='completed_local_trained_objective_comparison',profiles=profiles,
        original_paper_reproduction=False,summary=summaries,activity_complementarity=comparisons,
        scope=plan['scope'],seed=2026,source_hashes=evidence,analysis_sha256=digest(__file__),
        limitations=['One training seed; bootstrap captures session sampling, not training variability.',
            'Original 80000-hour pretraining absent; these results cannot validate the paper numerical claims.',
            'Per-recording gradient accumulation changes BatchNorm relative to simultaneous padded batches.',
            'Alpha2 has additional alpha1 warm-start training; alpha1-vs-alpha2 is not equal total training compute.',
            'No ASR, localization, clean-source or full-system recovery result is inferred from diarization coverage.',
            'LibriCSS has already been inspected by other methods; configuration was frozen before these model outputs.'])
    (output/'summary.json').write_text(json.dumps(summary,indent=2))

    prefix='beyond_der_local_'+tag
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.8),sharey=True)
    figure_rows=[]
    for ax,dataset in zip(axes,datasets):
        for i,p in enumerate(profiles):
            s=next(x for x in summaries if x['dataset']==dataset and x['profile']==p)
            result=s['DER_MI_FA_CF'];bottom=0
            for j,(component,color) in enumerate([('Miss','#D55E00'),('False alarm','#009E73'),('Confusion','#0072B2')],start=1):
                value=100*result['value'][j]
                ax.bar(i,value,bottom=bottom,width=.65,color=color,label=component if i==0 else None)
                bottom+=value
            if result['ci_low'] is not None:
                ax.errorbar(i,bottom,yerr=[[max(0,bottom-100*result['ci_low'][0])],[max(0,100*result['ci_high'][0]-bottom)]],
                    fmt='none',ecolor='#222222',capsize=3,lw=1)
            figure_rows.append(dict(dataset=dataset,profile=p,DER=bottom/100,CI_low=result['ci_low'][0],CI_high=result['ci_high'][0],sessions=s['sessions']))
        ax.set(title=dataset.upper(),xticks=range(len(profiles)),xticklabels=[LABELS[p] for p in profiles],xlabel='Training objective')
        ax.tick_params(axis='x',labelsize=7)
        ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Diarization error rate (%)')
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0,0,1,.91))
    save(fig,prefix+'_performance','Held-out local training comparison of full EEND-TA reconstructions. All models use 150 epochs per stage; alpha=2 warm-starts alpha=1. The original large-scale pretraining is unavailable. Stacks separate missed speech, false alarm and confusion; whiskers show 95% parent-cluster bootstrap intervals for pooled DER. Zero collar, overlap included, estimated count. These are not reproduced original-paper benchmark scores.',pd.DataFrame(figure_rows))

    for variable,ylabel,suffix in [('speaker_duration','Completely missed speakers (%)','speaker_duration'),
                                   ('overlap_ratio','Missed utterances (%)','overlap')]:
        chosen=[r for r in strata if r['variable']==variable]
        fig,axes=plt.subplots(1,2,figsize=(7.05,2.8),sharey=True)
        rows=[]
        labels=(['≤10','10–30','30–60','60–120','120–300','>300'] if variable=='speaker_duration'
                else ['0','(0,.25]','(.25,.5]','(.5,.75]','(.75,1]'])
        # Explicit IntervalIndex order avoids lexical-bin sorting.
        edges=([0,10,30,60,120,300,np.inf] if variable=='speaker_duration' else [-1e-12,0,.25,.5,.75,1])
        bin_order=[str(x) for x in pd.cut(pd.Series([],dtype=float),edges,include_lowest=True).cat.categories]
        for ax,dataset in zip(axes,datasets):
            for j,p in enumerate(profiles):
                for row in [r for r in chosen if r['dataset']==dataset and r['profile']==p]:
                    i=bin_order.index(row['bin']);rate=row['rates'];value=100*rate['value'][0]
                    lo=100*rate['ci_low'][0] if rate['ci_low'] is not None else value
                    hi=100*rate['ci_high'][0] if rate['ci_high'] is not None else value
                    ax.errorbar(i+(j-(len(profiles)-1)/2)*.15,value,yerr=[[max(0,value-lo)],[max(0,hi-value)]],
                        fmt=MARKERS[p],color=COLORS[p],capsize=2,ms=4,lw=1,label=LABELS[p] if i==min(bin_order.index(r['bin']) for r in chosen if r['dataset']==dataset and r['profile']==p) else None)
                    rows.append(dict(dataset=dataset,profile=p,bin=row['bin'],samples=row['samples'],rate=value/100,ci_low=lo/100,ci_high=hi/100))
            ax.set(title=dataset.upper(),xticks=range(len(labels)),xticklabels=labels,ylim=(-2,102),
                xlabel='Total speaker activity (s)' if variable=='speaker_duration' else 'Whole-utterance overlap ratio')
            ax.tick_params(axis='x',labelsize=7);ax.grid(axis='y',alpha=.18)
        axes[0].set_ylabel(ylabel);axes[1].legend(frameon=False,fontsize=7)
        fig.tight_layout()
        save(fig,prefix+'_'+suffix,'Failure strata for the locally trained full EEND-TA objective comparison. Speaker miss means zero correctly mapped speech across a recording; utterance miss means mapped activity recall below 5%. Error bars are 95% cluster bootstrap intervals over all independent parent sessions. The CSV includes every bin sample count. Empty bins are not plotted. These associations do not establish causality or reproduce the original training regime.',pd.DataFrame(rows))

    fig,axes=plt.subplots(1,2,figsize=(7.05,2.8),sharey=True);rows=[]
    for ax,dataset in zip(axes,datasets):
        for j,p in enumerate(profiles):
            m=metrics[(metrics.dataset==dataset)&(metrics.profile==p)]
            for number,g in m.groupby('reference_count'):
                grouped=g.assign(n=1).groupby('leakage_group')[['first_stop_count_absolute_error','n']].sum()
                rate=paired_rates(grouped[['first_stop_count_absolute_error']],grouped.n)
                v=rate['value'][0];lo=rate['ci_low'][0] if rate['ci_low'] is not None else v;hi=rate['ci_high'][0] if rate['ci_high'] is not None else v
                ax.errorbar(number+(j-(len(profiles)-1)/2)*.12,v,yerr=[[max(0,v-lo)],[max(0,hi-v)]],fmt=MARKERS[p],color=COLORS[p],capsize=2,ms=4,label=LABELS[p] if number==m.reference_count.min() else None)
                rows.append(dict(dataset=dataset,profile=p,reference_count=int(number),sessions=len(g),MAE=v,ci_low=lo,ci_high=hi))
        counts=sorted(metrics.loc[metrics.dataset==dataset,'reference_count'].unique())
        ax.set(title=dataset.upper(),xlabel='Reference speakers per recording',xticks=counts,
               xlim=(min(counts)-.45,max(counts)+.45));ax.grid(axis='y',alpha=.18)
    axes[0].set_ylabel('Speaker-count MAE (speakers)');axes[1].legend(frameon=False,fontsize=7)
    fig.tight_layout()
    save(fig,prefix+'_counting','Speaker-count error from the first-stop existence decoder, distinct from the number of output streams containing active frames. Estimates use the frozen 0.5 threshold without reference speaker counts. Whiskers are 95% parent-cluster intervals within each count stratum. LibriCSS has eight reference speakers in every recording, so it cannot establish a trend across speaker counts. Sample counts and intervals are retained in the CSV.',pd.DataFrame(rows))
    print(json.dumps(dict(status=summary['status'],profiles=profiles,output=str(output))),flush=True)


if __name__=='__main__':
    main()
