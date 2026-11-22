"""Evaluate frozen target-voice choices on identical decoder waveforms."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest, read_jsonl, write_jsonl
from experiments.figures import plt, save

M=Path('results/metrics')
OUT=M/'spatialnet_corpus_voice_choice'
NATIVE=M/'spatialnet_thousand_updates_libricss'


def summarize(frame):
    cols=['reference_words','raw_errors','reference_choice','mixture_errors','enrollment_errors','lexical_errors']
    summed=frame.groupby('leakage_group')[cols].sum().to_numpy()
    sampling=summed[np.random.default_rng(2026).integers(0,len(summed),(2000,len(summed)))].sum(1)
    result=dict(n=len(frame),parents=len(summed),enrolled=int(frame.enrolled.sum()),**{k:int(v) for k,v in zip(cols,summed.sum(0))})
    for policy in ('mixture','enrollment','lexical'):
        label=policy+'_errors';col=cols.index(label)
        s=frame[label];r=frame.raw_errors
        result[policy+'_new_exact']=int((s.eq(0)&r.gt(0)).sum())
        result[policy+'_damaged_exact']=int((s.gt(0)&r.eq(0)).sum())
        result[policy+'_equal_reference_choice']=int(s.eq(frame.reference_choice).sum())
        result[policy+'_delta_CI95']=np.quantile((sampling[:,col]-sampling[:,1])/sampling[:,0],[.025,.975]).tolist() if len(summed)>1 else None
    return result


def analyze(name):
    root=OUT/name;root.mkdir(parents=True,exist_ok=True)
    base=NATIVE/name/'utterances.jsonl'
    lexical=M/'spatialnet_transcript_consistency'/name/'utterances.jsonl'
    if not base.exists() or not lexical.exists():return
    if name=='first':receipts=[OUT/'groups/first_utterances.json']
    else:
        all_done=OUT/'predictions_complete.json'
        if not all_done.exists():return
        complete=json.loads(all_done.read_text())
        receipts=[OUT/'groups'/(group+'.json') for group in complete['groups']]
        if any(digest(p)!=complete['groups'][p.stem] for p in receipts):raise ValueError('Changed receipt')
    if not all(p.exists() for p in receipts):return
    frozen={str(p):digest(p) for p in receipts}
    result=root/'summary.json'
    if result.exists():
        earlier=json.loads(result.read_text())
        if earlier['receipts']!=frozen or digest(root/'utterances.jsonl')!=earlier['results_sha256'] or earlier['source_sha256']!=digest(__file__):
            raise ValueError('Changed voice analysis')
        return
    preds={}
    for item in receipts:
        seal=json.loads(item.read_text());p=item.with_suffix('.jsonl')
        if digest(p)!=seal['decision_sha256']:raise ValueError('Changed acoustic choices')
        for r in read_jsonl(p):
            if r['key'] in preds:raise ValueError('Duplicate acoustic choice')
            preds[r['key']]=r
    prior=json.loads((OUT/'development_enrollment.json').read_text())
    words={r['native_utterance_id']:r for r in read_jsonl(lexical)}
    ledger=[]
    for r in read_jsonl(base):
        key=r['native_utterance_id'];p=preds[key];d=words[key];label=r['ground_truth_speaker']
        if p['speaker']!=label or p['output_sha256']!=r['output_sha256'] or p['verified_input_sha256']!=r['source_sha256']:raise ValueError('Mismatched source voice')
        idx=p['mixture_stream'];j=p['enrolled_stream'];e=r['stream_errors'][idx];es=r['stream_errors'][j] if j is not None else r['raw_errors']
        if (j is not None)!=(label in prior):raise ValueError('Invalid enrollment coverage')
        ledger.append(dict(r,baseline_prediction='SpatialNet-Small_1000_ECAPA_original_mix',asr_hypothesis=r['streams'][idx],asr_error=e>0,
            word_errors=e,WER=e/r['reference_words'],recovery_success=r['raw_errors']>0 and e==0,previously_exact_damaged=r['raw_errors']==0 and e>0,
            recovery_action='fixed_separation_mixture_voice',prediction_status='oracle_boundary_prediction_only_mixture_choice',reference_choice=r['word_errors'],
            mixture_stream=idx,mixture_scores=p['mixture_scores'],mixture_errors=e,enrolled=j is not None,enrolled_stream=j,
            enrollment_source=prior.get(label),enrollment_scores=p['enrolled_scores'],enrollment_errors=es,
            enrollment_hypothesis=r['streams'][j] if j is not None else r['baseline_asr_hypothesis'],
            lexical_errors=d['selected_errors'],acoustic_comparison_seconds=p['cpu_seconds']))
    f=pd.DataFrame(ledger);expect=54 if name=='first' else 4479
    if len(f)!=expect or len(preds)!=expect or len(words)!=expect:raise ValueError('Incomplete voice cohort')
    write_jsonl(root/'utterances.jsonl',ledger)
    conditions={'all':f,'eligible development enrollment':f[f.enrolled],'no eligible enrollment':f[~f.enrolled],
        'source absent from dev':f[~f.source_seen_in_dev],'initial SC miss':f[f.initially_SC_missed]}
    bins=['0','0–25','25–50','50–75','75–100']
    overlap=pd.cut(f.overlap_ratio,[-1e-7,0,.25,.5,.75,1+1e-7],labels=bins)
    conditions.update({str(k):x for k,x in f.groupby(overlap,observed=True)})
    cells={k:summarize(v) for k,v in conditions.items() if len(v)}
    if name=='all':
        fig,axes=plt.subplots(1,2,figsize=(7,2.9),layout='constrained',gridspec_kw={'width_ratios':[1.35,1]})
        locations=np.arange(len(bins))
        for k,c,mkr,disp in [('mixture','#306d82','o',-.13),('lexical','#ab6845','^',.13)]:
            for x,b in enumerate(bins):
                cell=cells[b];w=cell['reference_words'];delta=100*(cell[k+'_errors']-cell['raw_errors'])/w
                lo,hi=100*np.array(cell[k+'_delta_CI95'])
                axes[0].errorbar([x+disp],[delta],yerr=[[max(0,delta-lo)],[max(0,hi-delta)]],c=c,fmt=mkr,ms=4,lw=1.15,capsize=2,label=({'mixture':'Raw voice','lexical':'Raw words'}[k] if x==0 else None))
        axes[0].axhline(0,c='#656d75',ls='--',lw=.7);axes[0].set_xticks(locations,bins,rotation=22);axes[0].set_xlabel('Utterance overlap (%)')
        axes[0].set_ylabel('WER change vs. raw (pp)');axes[0].legend(frameon=False,fontsize=7)
        labels=['Raw voice','Past voice','Raw words'];group=cells['eligible development enrollment']
        for i,k in enumerate(['mixture','enrollment','lexical']):
            n=group[k+'_new_exact'];h=group[k+'_damaged_exact']
            axes[1].barh(i,n,color='#387c80',height=.5,label='Newly exact' if i==0 else None)
            axes[1].barh(i,-h,color='#b26a53',height=.5,label='Lost exact' if i==0 else None)
        axes[1].axvline(0,c='#606568',lw=.6);axes[1].set_yticks(range(3),labels);axes[1].invert_yaxis()
        axes[1].set_xlabel('Utterances (losses to left)');axes[1].legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncols=2,fontsize=7)
        save(fig,'spatialnet_full_acoustic_verification','Left, same 1,000-update SpatialNet streams on every LibriCSS test utterance. Stream selection uses acoustic speaker similarity to the mixture or word-edit distance to its transcript. Paired intervals resample nine parent sessions. Right, exact recognition gained and lost versus the raw channel among utterances with a source-disjoint development voice enrollment. Past voice receives the known target speaker. All policies receive the supplied utterance boundaries. The author-trained public demonstrations are a separate cohort.',pd.DataFrame([dict(condition=k,**v) for k,v in cells.items()]))
    s=dict(scope=name,conditions=cells,receipts=frozen,results_sha256=digest(root/'utterances.jsonl'),
        native_source_sha256=digest(base),lexical_source_sha256=digest(lexical),source_sha256=digest(__file__),
        cpu_seconds=float(f.acoustic_comparison_seconds.sum()),unique_development_enrollments=len(prior),protocol_sha256=digest(OUT/'protocol.json'))
    result.write_text(json.dumps(s,indent=2)+'\n');print(name,cells['all'],flush=True)


if __name__=='__main__':
    for cohort in ['first','all']:analyze(cohort)
