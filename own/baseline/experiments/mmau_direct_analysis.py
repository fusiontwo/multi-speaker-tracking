"""Original author scoring of all public MMAU test-mini DIRECT outputs."""
from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd
from evaluation.io import digest,read_jsonl,write_jsonl
from experiments.figures import plt,save,ci
ROOT=Path('results/metrics/mmau_direct_full')


def category_key(value):
    """Keep original labels; official metadata has 13 singleton-list values."""
    if isinstance(value,str):return value
    if isinstance(value,list) and len(value)==1 and isinstance(value[0],str):return value[0]
    raise ValueError('Unsupported category annotation; do not silently collapse multiple labels')


def main():
    done=json.loads((ROOT/'completion.json').read_text());protocol=json.loads((ROOT/'protocol.json').read_text())
    if done['items']!=1000 or done['predictions_sha256']!=digest(ROOT/'predictions.jsonl'):
        raise ValueError('All predictions must be finalized before scoring')
    if protocol['metadata_sha256']!=digest('data_external/mmau/metadata.jsonl'):raise ValueError('Metadata changed')
    predictions=read_jsonl(ROOT/'predictions.jsonl');metadata=read_jsonl('data_external/mmau/metadata.jsonl')
    gt={x['id']:x for x in metadata}
    if len(predictions)!=len(gt) or {p['id'] for p in predictions}!=set(gt):raise ValueError('Missing IDs')
    source=Path('docs/sources/mmau/evaluation.py')
    spec=importlib.util.spec_from_file_location('mmau_original_grader',source)
    grader=importlib.util.module_from_spec(spec);spec.loader.exec_module(grader)
    rows=[];official=[]
    for pred in predictions:
        g=gt[pred['id']];a=pred['answer'];choice=a['choice']
        if a['valid'] and (type(choice) is not int or not 0<=choice<len(g['choices'])):raise ValueError('Invalid choice index')
        text=g['choices'][choice] if a['valid'] else a['raw']
        official.append(dict(g,model_output=text)) # Actual script key; README says model_prediction.
        rows.append(dict(dataset='MMAU_test_mini',id=pred['id'],question=g['question'],choices=g['choices'],
            reference_answer=g['answer'],prediction=a,correct=bool(grader.string_match(g['answer'],text,g['choices'])),
            strict_correct=bool(a['valid'] and text==g['answer']),valid=bool(a['valid']),
            task=g['task'],difficulty=g['difficulty'],category=g['category'],subcategory=g['sub-category'],
            source_dataset=g['dataset'],audio_hash=pred['audio_sha256'],
            duration_seconds=pred['duration_seconds'],retained_seconds=pred['retained_samples']/16000,
            truncated=bool(pred['truncated_samples']),warm_seconds=pred['warm_end_to_end_seconds'],
            peak_gpu_bytes=pred['peak_gpu_allocated_bytes'],ground_truth_speaker_id=None,speaker_count=None,
            overlap_ratio=None,spatial_metadata=None,recovery_action='DIRECT',recovery_success=None,
            prediction_protocol_sha256=pred['protocol_sha256']))
    df=pd.DataFrame(rows);groups=[]
    for field in ['task','difficulty','category','subcategory','source_dataset','truncated']:
        key=df[field].map(category_key) if field=='category' else df[field]
        for value,g in df.groupby(key):
            mean,lo,hi=ci(g,cluster='audio_hash')
            strict,strict_lo,strict_hi=ci(g,value='strict_correct',cluster='audio_hash')
            groups.append(dict(grouping=field,group=str(value),n=len(g),correct=int(g.correct.sum()),
                accuracy=float(mean),ci_low=lo,ci_high=hi,strict_correct=int(g.strict_correct.sum()),
                strict_accuracy=float(strict),strict_ci_low=strict_lo,strict_ci_high=strict_hi,
                audio_hash_clusters=int(g.audio_hash.nunique()),invalid=int((~g.valid).sum())))
    mean,lo,hi=ci(df,cluster='audio_hash')
    _,strict_lo,strict_hi=ci(df,value='strict_correct',cluster='audio_hash')
    executions=[json.loads(p.read_text()) for p in ROOT.glob('execution_*.json')]
    summary=dict(status='completed_all_1000_public_MMAU_test_mini_DIRECT_inputs',items=len(rows),
        correct=int(df.correct.sum()),accuracy=float(mean),ci95_audio_hash_bootstrap=[lo,hi],
        strict_correct=int(df.strict_correct.sum()),strict_accuracy=float(df.strict_correct.mean()),
        protocol_primary_metric='strict_accuracy: frozen invalid-answer policy counts format violations as incorrect',
        author_metric='accuracy: unchanged author scorer applied to option text or unmodified invalid raw answer',
        strict_ci95_audio_hash_bootstrap=[strict_lo,strict_hi],
        author_credited_invalid_answers=int((df.correct&~df.valid).sum()),
        author_credited_wrong_valid_options=int((df.correct&df.valid&~df.strict_correct).sum()),
        author_rejected_strict_answers=int((~df.correct&df.strict_correct).sum()),
        singleton_list_category_annotations=sum(isinstance(g['category'],list) for g in metadata),
        category_grouping_policy='Singleton-list labels are grouped with the same string label; raw annotation is preserved in question records',
        original_scoring_disagreements=int((df.correct!=df.strict_correct).sum()),invalid_answers=int((~df.valid).sum()),
        audio_hash_clusters=int(df.audio_hash.nunique()),bootstrap_resamples=2000,bootstrap_seed=2026,groups=groups,
        truncated_items=int(df.truncated.sum()),total_discarded_seconds=float((df.duration_seconds-df.retained_seconds).clip(lower=0).sum()),
        total_audio_seconds=float(df.duration_seconds.sum()),warm_seconds=float(df.warm_seconds.sum()),
        model_load_seconds=sum(x['model_load_seconds'] for x in executions),
        warm_latency_quantiles_seconds={str(q):float(df.warm_seconds.quantile(q)) for q in (.5,.9,.95,.99)},
        warm_RTF_native_audio=float(df.warm_seconds.sum()/df.duration_seconds.sum()),
        peak_gpu_allocated_bytes=int(df.peak_gpu_bytes.max()),
        predictions_sha256=digest(ROOT/'predictions.jsonl'),protocol_sha256=digest(ROOT/'protocol.json'),
        author_grader_sha256=digest(source),code_sha256=digest(__file__),
        source_provenance=json.loads(Path('data_external/mmau/provenance.json').read_text()),
        limitations=['Public 1000-item test-mini, not the 9000 hidden-answer test partition',
            'Original RAISE does not identify the MMAU revision/partition or release exact prompts',
            'Original Qwen DIRECT component only; no routing, generation or extraction',
            'Exact duplicate audio hashes are clustered; underlying recording/speaker lineage is unavailable, so CI may understate dependence',
            'Explicit official-frontend 30s prefix; polyphase resampling is a disclosed adapter choice',
            'No speaker-activity/DOA labels and no multi-speaker failure attribution'])
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    (ROOT/'author_grader_input.json').write_text(json.dumps(official,ensure_ascii=False))
    write_jsonl('results/failure_analysis/mmau_direct_questions.jsonl',rows)
    write_jsonl(ROOT/'author_scoring_disagreements.jsonl',[
        dict(r,disagreement_type='author_credited_invalid_format' if not r['valid'] else
            'author_credited_wrong_valid_option' if r['correct'] else 'author_rejected_strict_answer')
        for r in rows if r['correct']!=r['strict_correct']])
    collisions=[]
    for item in metadata:
        wrong=[c for c in item['choices'] if c!=item['answer'] and grader.string_match(item['answer'],c,item['choices'])]
        if wrong:collisions.append(dict(id=item['id'],question=item['question'],answer=item['answer'],wrong_options_credited_by_author=wrong))
    (ROOT/'author_choice_collision_audit.json').write_text(json.dumps(dict(
        questions=len(metadata),collision_questions=len(collisions),cases=collisions,
        scope='Post-hoc deterministic audit of unchanged author token-set scoring, not model performance'),indent=2))
    df.drop(columns=['prediction','choices']).to_csv('results/tables/mmau_direct_questions.csv',index=False)
    table=pd.DataFrame(groups);table.to_csv('results/tables/mmau_direct_groups.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(7.05,3.0),sharey=True)
    for ax,field,order in zip(axes,['task','difficulty'],[['sound','music','speech'],['easy','medium','hard']]):
        g=table[table.grouping==field].set_index('group').loc[order]
        for offset,column,low_key,high_key,color,label in [
            (-.18,'strict_accuracy','strict_ci_low','strict_ci_high','#D55E00','Strict option policy'),
            (.18,'accuracy','ci_low','ci_high','#0072B2','Author scorer')]:
            x=np.arange(3)+offset;y=100*g[column].to_numpy()
            low=100*g[low_key].to_numpy();high=100*g[high_key].to_numpy()
            ax.bar(x,y,color=color,width=.34,edgecolor='white',label=label)
            ax.errorbar(x,y,yerr=np.vstack((y-low,high-y)),fmt='none',ecolor='#333333',capsize=2,lw=.8)
            for xi,yi,upper in zip(x,y,high):ax.text(xi,upper+2.5,f'{yi:.1f}',ha='center',fontsize=7)
        ax.set(xticks=range(3),xticklabels=[f'{x.capitalize()}\nn={int(g.loc[x,"n"])}' for x in order],
            ylim=(0,100),xlabel='Audio task' if field=='task' else 'Author difficulty annotation')
        ax.grid(axis='y',alpha=.16)
    axes[0].set_ylabel('Answer accuracy (%)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,fontsize=8)
    fig.tight_layout(rect=(0,.07,1,1))
    save(fig,'mmau_direct_public_partition',
        'Original Qwen2-Audio-7B-Instruct DIRECT with the same fixed reconstructed prompt on all 1,000 public MMAU test-mini questions. Orange bars use the frozen primary option policy (format violations count as incorrect); blue bars use the unchanged author scorer on exact option text or unmodified invalid raw answers. Git and Hugging Face annotations agree exactly after removal of published option-letter prefixes. Intervals use 2,000 exact-audio-hash cluster bootstrap resamples; original recording lineage is unavailable, so these are conditional descriptive intervals. Long clips are explicitly cropped by the official 30-second frontend policy. This is not the 9,000 hidden-answer test set, full RAISE, or a speaker-diarization benchmark.',table[table.grouping.isin(['task','difficulty'])])
    print(json.dumps({k:v for k,v in summary.items() if k not in ('groups','source_provenance')},indent=2))


if __name__=='__main__':main()
