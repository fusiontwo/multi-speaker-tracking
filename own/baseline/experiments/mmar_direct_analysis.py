"""Separate, post-inference grading of all 1,000 MMAR DIRECT predictions."""
from pathlib import Path
import importlib.util
import json
from urllib.parse import parse_qs,urlparse
import numpy as np
import pandas as pd
from evaluation.io import read_jsonl,write_jsonl,digest
from experiments.figures import plt,save,ci

ROOT=Path('results/metrics/mmar_direct_full')


def source_group(item):
    parsed=urlparse(item['url'])
    if 'youtube' in parsed.netloc:
        query_id=parse_qs(parsed.query).get('v')
        if query_id:return 'youtube:'+query_id[0]
        parts=parsed.path.strip('/').split('/')
        if len(parts)==2 and parts[0] in ('shorts','embed','live'):
            return 'youtube:'+parts[1]
        raise ValueError('Unresolved YouTube video identifier: '+item['url'])
    if parsed.netloc=='youtu.be':return 'youtube:'+parsed.path.strip('/')
    return parsed.netloc+parsed.path.rstrip('/')


def main():
    done=json.loads((ROOT/'completion.json').read_text());protocol=json.loads((ROOT/'protocol.json').read_text())
    if done['items']!=1000 or done['predictions_sha256']!=digest(ROOT/'predictions.jsonl'):
        raise ValueError('Full prediction set must be finalized before grading')
    if protocol['metadata_sha256']!=digest('docs/sources/mmar/MMAR-meta.jsonl'):
        raise ValueError('Grading metadata changed')
    predictions=read_jsonl(ROOT/'predictions.jsonl');metadata=read_jsonl('docs/sources/mmar/MMAR-meta.jsonl')
    keys={x['id'] for x in predictions}
    if len(keys)!=1000 or keys!={x['id'] for x in metadata}:raise ValueError('Prediction/GT IDs mismatch')
    official_path=Path('docs/sources/mmar/evaluation.py')
    spec=importlib.util.spec_from_file_location('original_mmar_grader',official_path)
    scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    gt={x['id']:x for x in metadata};rows=[];official=[]
    for p in predictions:
        g=gt[p['id']];a=p['answer'];choice=a['choice']
        valid=bool(a['valid'])
        if valid and (type(choice) is not int or not 0<=choice<len(g['choices'])):
            raise ValueError('Invalid declared choice')
        text=g['choices'][choice] if valid else a['raw']
        correct=valid and text==g['answer']
        author_correct=bool(scorer.string_match(g['answer'],text,g['choices']))
        official.append(dict(g,answer_prediction=text))
        rows.append(dict(dataset='MMAR',id=p['id'],source_group=source_group(g),question=g['question'],
            choices=g['choices'],reference_answer=g['answer'],prediction=a,
            strict_correct=bool(correct),correct=author_correct,valid=valid,
            modality=g['modality'],category=g['category'],subcategory=g.get('sub-category'),
            source=g['source'],duration_seconds=p['duration_seconds'],
            retained_seconds=p['retained_samples']/p['retained_sample_rate'],
            truncated_samples=p['truncated_samples'],truncated=bool(p['truncated_samples']),
            warm_seconds=p['warm_end_to_end_seconds'],peak_gpu_bytes=p['peak_gpu_allocated_bytes'],
            uniform_guess_expected_accuracy=1/len(g['choices']),
            previously_exposed_debug_item=p['id']==protocol['previously_exposed_debug_id'],
            ground_truth_speaker_id=None,speaker_count=None,overlap_ratio=None,spatial_metadata=None,
            recovery_action='DIRECT',speaker_miss=None,speaker_confusion=None,recovery_success=None,
            correctness_unit='Whole audio multiple-choice question; no diarization annotation',
            prediction_timestamp_ns=p['timestamp_ns'],prediction_protocol_sha256=p['protocol_sha256']))
    df=pd.DataFrame(rows);groups=[]
    for field in ('modality','category','subcategory','source','truncated'):
        for value,g in df.groupby(field,dropna=False):
            mean,low,high=ci(g,cluster='source_group')
            strict,strict_low,strict_high=ci(g,value='strict_correct',cluster='source_group')
            groups.append(dict(grouping=field,group=str(value),n=len(g),sources=g.source_group.nunique(),
                correct=int(g.correct.sum()),accuracy=mean,ci_low=low,ci_high=high,
                strict_correct=int(g.strict_correct.sum()),strict_accuracy=strict,
                strict_ci_low=strict_low,strict_ci_high=strict_high,
                uniform_guess_expected_accuracy=g.uniform_guess_expected_accuracy.mean(),
                invalid=int((~g.valid).sum()),warm_seconds=float(g.warm_seconds.sum())))
    accuracy,lo,hi=ci(df,cluster='source_group')
    _,strict_lo,strict_hi=ci(df,value='strict_correct',cluster='source_group')
    unseen=df[~df.previously_exposed_debug_item]
    executions=[json.loads(x.read_text()) for x in ROOT.glob('execution_*.json')]
    summary=dict(status='completed_all_1000_MMAR_DIRECT_component_inputs',items=len(rows),
        correct=int(df.correct.sum()),accuracy=float(accuracy),ci95_source_bootstrap=[lo,hi],
        strict_correct=int(df.strict_correct.sum()),strict_accuracy=float(df.strict_correct.mean()),
        protocol_primary_metric='strict_accuracy: frozen invalid-answer policy counts format violations as incorrect',
        author_metric='accuracy: unchanged author scorer applied to option text or unmodified invalid raw answer',
        strict_ci95_source_bootstrap=[strict_lo,strict_hi],
        author_credited_invalid_answers=int((df.correct&~df.valid).sum()),
        author_credited_wrong_valid_options=int((df.correct&df.valid&~df.strict_correct).sum()),
        author_rejected_strict_answers=int((~df.correct&df.strict_correct).sum()),
        original_scoring_disagreements=int((df.correct!=df.strict_correct).sum()),
        invalid_answers=int((~df.valid).sum()),source_clusters=int(df.source_group.nunique()),
        bootstrap_resamples=2000,bootstrap_seed=2026,groups=groups,
        excluding_prior_debug_item=dict(items=len(unseen),correct=int(unseen.correct.sum()),accuracy=float(unseen.correct.mean()),
            strict_correct=int(unseen.strict_correct.sum()),strict_accuracy=float(unseen.strict_correct.mean())),
        truncated_items=int(df.truncated.sum()),total_discarded_seconds=float((df.duration_seconds-df.retained_seconds).clip(lower=0).sum()),
        total_audio_seconds=float(df.duration_seconds.sum()),total_retained_seconds=float(df.retained_seconds.sum()),
        warm_seconds=float(df.warm_seconds.sum()),model_load_seconds=sum(r['model_load_seconds'] for r in executions),
        warm_latency_quantiles_seconds={str(q):float(df.warm_seconds.quantile(q)) for q in (.5,.9,.95,.99)},
        warm_RTF_native_audio=float(df.warm_seconds.sum()/df.duration_seconds.sum()),
        peak_gpu_allocated_bytes=int(df.peak_gpu_bytes.max()),uniform_guess_expectation=float(df.uniform_guess_expected_accuracy.mean()),
        predictions_sha256=digest(ROOT/'predictions.jsonl'),protocol_sha256=digest(ROOT/'protocol.json'),
        author_grader_sha256=digest(official_path),analysis_code_sha256=digest(__file__),
        limitations=['DIRECT only; original router, IMAGINE and EXTRACT not evaluated',
            'Reconstructed prompt; no original-author template or full RAISE accuracy claim',
            '17 native clips exceed 30 s; explicit official-frontend prefix policy, crop records retained',
            'Source-cluster interval is descriptive uncertainty for this public benchmark; no population sampling guarantee',
            'No per-speaker/overlap/localization ground truth; no multi-speaker failure attribution',
            'CPU offload/device map and observed warm inference recorded; FLOPs unmeasured'])
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    write_jsonl(ROOT/'author_grader_input.jsonl',official)
    write_jsonl('results/failure_analysis/mmar_direct_questions.jsonl',rows)
    disagreements=[dict(r,disagreement_type='author_credited_invalid_format' if not r['valid'] else
                        'author_credited_wrong_valid_option' if r['correct'] else 'author_rejected_strict_answer')
                   for r in rows if r['correct']!=r['strict_correct']]
    write_jsonl(ROOT/'author_scoring_disagreements.jsonl',disagreements)
    collisions=[]
    for item in metadata:
        wrong=[c for c in item['choices'] if c!=item['answer'] and scorer.string_match(item['answer'],c,item['choices'])]
        if wrong:collisions.append(dict(id=item['id'],question=item['question'],answer=item['answer'],
            wrong_options_credited_by_author=wrong))
    (ROOT/'author_choice_collision_audit.json').write_text(json.dumps(dict(
        questions=len(metadata),collision_questions=len(collisions),cases=collisions,
        scope='Post-hoc deterministic audit of unchanged author token-set scoring, not model performance'),indent=2))
    pd.DataFrame(groups).to_csv('results/tables/mmar_direct_groups.csv',index=False)
    df.drop(columns=['prediction','choices']).to_csv('results/tables/mmar_direct_question_metrics.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(7.05,3.7),gridspec_kw={'width_ratios':[1.15,1.]})
    labels={'sound':'Sound','music':'Music','speech':'Speech','mix-sound-music':'Sound + music',
        'mix-sound-speech':'Sound + speech','mix-music-speech':'Music + speech','mix-sound-music-speech':'Sound + music + speech'}
    table=pd.DataFrame(groups)
    for ax,field in zip(axes,['modality','category']):
        subset=table[table.grouping==field].copy()
        if field=='modality':subset=subset.set_index('group').loc[list(labels)].reset_index()
        y=np.arange(len(subset))
        values=100*subset.accuracy.to_numpy();low=100*subset.ci_low.to_numpy();high=100*subset.ci_high.to_numpy()
        ax.errorbar(values,y-.10,xerr=np.vstack([values-low,high-values]),fmt='o',markersize=4,
            color='#0072B2',ecolor='#0072B2',capsize=2,lw=1,label='Author scorer, 95% CI')
        strict=100*subset.strict_accuracy.to_numpy()
        ax.errorbar(strict,y+.10,xerr=np.vstack([strict-100*subset.strict_ci_low.to_numpy(),
                    100*subset.strict_ci_high.to_numpy()-strict]),fmt='s',markersize=3.5,
            color='#D55E00',capsize=2,lw=1,label='Strict option policy, 95% CI')
        ax.plot(100*subset.uniform_guess_expected_accuracy,y,'|',color='#888888',markersize=10,label='Uniform-choice expectation')
        text=[labels.get(r.group,r.group.replace(' Layer',''))+f' (n={r.n})' for r in subset.itertuples()]
        ax.set(yticks=y,yticklabels=text,xlabel='Answer accuracy (%)',xlim=(0,100),title='Audio modality' if field=='modality' else 'Reasoning category')
        ax.invert_yaxis();ax.grid(axis='x',alpha=.16)
    handles,legend=axes[0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='lower center',bbox_to_anchor=(.5,-.025),ncol=2,frameon=False,fontsize=7)
    fig.tight_layout(rect=(0,.10,1,1))
    save(fig,'mmar_direct_full_accuracy',
        'Original Qwen2-Audio-7B-Instruct DIRECT component on all 1,000 pinned MMAR questions. The frozen primary option policy counts format violations as incorrect (orange squares). The original author scorer separately assesses exact option text or unmodified invalid raw responses (blue circles); no answer-key repair is performed. Error bars are 95% video-source-cluster bootstrap intervals (2,000 resamples, seed 2026). Gray ticks are mathematical uniform-choice expectations, not measured random-model runs. A reconstructed prompt and explicit 30-second prefix policy are used; 17 native clips exceed the limit. This is neither full RAISE nor a speaker-diarization experiment.',table[table.grouping.isin(['modality','category'])])
    print(json.dumps({k:v for k,v in summary.items() if k!='groups'},indent=2))


if __name__=='__main__':main()
