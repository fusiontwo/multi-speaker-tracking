"""Seal reference-free choices from the raw and separated Kaldi hypotheses, then grade them."""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from evaluation.io import digest, read_jsonl, write_jsonl
from experiments.figures import plt, save

M=Path('results/metrics')
SEP=M/'spatialnet_thousand_updates_libricss'
OUT=M/'spatialnet_transcript_consistency'
CFG=Path('configs/spatialnet_transcript_consistency.json')
RAW=M/'libricss_original_asr_test/all_decoder_outputs.jsonl'
DEV=M/'libricss_original_asr_dev/summary.json'


def decision(raw,streams):
    distances=[Levenshtein.distance(raw,s) for s in streams]
    return int(distances[1]<distances[0]),distances


def bind(path,value):
    if path.exists():
        if json.loads(path.read_text())!=value:raise ValueError('Frozen record changed: '+str(path))
    else:path.write_text(json.dumps(value,indent=2)+'\n')


def predict(dest, folders, expected):
    receipt=dest/'predictions_complete.json'
    paths=[d/'hypotheses.jsonl' for d in folders]
    hashes={str(p):digest(p) for p in paths}
    for f in folders:
        if json.loads((f/'completion.json').read_text())['asr']['predictions_sha256']!=hashes[str(f/'hypotheses.jsonl')]:
            raise ValueError('Separated decoder changed')
    protocol=dict(raw_sha256=digest(RAW),dev_sha256=digest(DEV),config_sha256=digest(CFG),source_sha256=digest(__file__),groups=hashes)
    bind(dest/'protocol.json',protocol)
    if receipt.exists():
        prior=json.loads(receipt.read_text())
        if prior['decisions_sha256']!=digest(dest/'decisions.jsonl') or prior['protocol_sha256']!=digest(dest/'protocol.json'):
            raise ValueError('Mismatch with sealed transcript choices')
        return
    settings=json.loads(DEV.read_text())['corrected_dev_min']
    def retain(v):return all(settings[k]==v[k] for k in ('lmwt','word_insertion_penalty'))
    raw=[v['hypotheses'] for v in read_jsonl(RAW) if retain(v)]
    if len(raw)!=1:raise ValueError('Missing development-frozen raw hypotheses')
    results=[];keys=set()
    for p in paths:
        lines=read_jsonl(p)
        if len(lines)!=1 or not retain(lines[0]):raise ValueError('Development settings changed')
        hyps=lines[0]['hypotheses'];ids={w.rsplit('_',1)[0] for w in hyps}
        if keys & ids or len(hyps)!=2*len(ids):raise ValueError('Duplicate or missing separated outputs')
        keys.update(ids)
        for key in sorted(ids):
            streams=[hyps[key+'_'+str(i)] for i in range(2)]
            start=time.perf_counter_ns()
            choice,dist=decision(raw[0][key],streams)
            elapsed=time.perf_counter_ns()-start
            results.append(dict(native_utterance_id=key,stream=choice,distances=dist,choice_ns=elapsed,
                raw_hypothesis=raw[0][key],selected_hypothesis=streams[choice]))
    if len(results)!=expected:raise ValueError('Incomplete cohort')
    write_jsonl(dest/'decisions.jsonl',results)
    bind(receipt,dict(decisions=len(results),decisions_sha256=digest(dest/'decisions.jsonl'),protocol_sha256=digest(dest/'protocol.json')))


def stats(x):
    if x.empty:return None
    columns=['reference_words','raw_errors','fixed_errors','selected_errors','oracle_errors','bypass_oracle']
    grouped=x.groupby('leakage_group')[columns].sum().to_numpy()
    sums=grouped.sum(0)
    boot=grouped[np.random.default_rng(2026).integers(0,len(grouped),(2000,len(grouped)))].sum(1)
    ci=np.quantile((boot[:,3]-boot[:,1])/boot[:,0],[.025,.975]).tolist() if len(grouped)>1 else None
    return dict(n=len(x),parents=len(grouped),**{k:int(v) for k,v in zip(columns,sums)},delta_vs_raw_CI95=ci,
        tied_evidence=int(x.tied.sum()),new_exact=int((x.raw_errors.gt(0)&x.selected_errors.eq(0)).sum()),
        damaged_exact=int((x.raw_errors.eq(0)&x.selected_errors.gt(0)).sum()),
        raw_improved=int(x.raw_errors.gt(x.selected_errors).sum()),raw_harmed=int(x.raw_errors.lt(x.selected_errors).sum()),
        oracle_ties_included=int(x.oracle_errors.eq(x.selected_errors).sum()),decision_ns=int(x.choice_ns.sum()))


def evaluate(scope):
    src=SEP/scope
    if not (src/'summary.json').exists():return
    dest=OUT/scope;dest.mkdir(exist_ok=True,parents=True)
    expected=json.loads(CFG.read_text())['cohorts'][scope]
    folders=sorted(p.parent for p in (SEP/'groups').glob('*/completion.json')) if scope=='all' else [SEP/'groups/first_utterances']
    predict(dest,folders,expected)
    if (dest/'summary.json').exists():
        prior=json.loads((dest/'summary.json').read_text())
        if prior['results_sha256']!=digest(dest/'utterances.jsonl') or prior['reference_source_sha256']!=digest(src/'utterances.jsonl'):
            raise ValueError('Graded decisions changed')
        return
    outputs={r['native_utterance_id']:r for r in read_jsonl(dest/'decisions.jsonl')}
    rows=[]
    for r in read_jsonl(src/'utterances.jsonl'):
        d=outputs[r['native_utterance_id']]
        if d['raw_hypothesis']!=r['baseline_asr_hypothesis'] or d['selected_hypothesis']!=r['streams'][d['stream']]:
            raise ValueError('Reference registration failed')
        e=Levenshtein.distance(r['asr_reference'],d['selected_hypothesis']);oracle=min(r['stream_errors'])
        if e!=r['stream_errors'][d['stream']] or oracle!=r['word_errors']:raise ValueError('Independent word-edit scoring disagrees')
        rows.append(dict(r,**{k:d[k] for k in ('choice_ns','distances','selected_hypothesis','stream')},
            selected_errors=e,word_errors=e,asr_hypothesis=d['selected_hypothesis'],WER=e/r['reference_words'],
            asr_error=e>0,recovery_success=r['raw_errors']>0 and e==0,previously_exact_damaged=r['raw_errors']==0 and e>0,
            baseline_prediction='SpatialNet-Small_1000_raw_transcript_consistency',prediction_status='oracle_boundary_prediction_only_stream_choice',
            recovery_action='fixed_separation_minimum_edits_to_estimated_raw_transcript',oracle_errors=oracle,fixed_errors=r['stream_errors'][0],
            bypass_oracle=min(oracle,r['raw_errors']),tied=d['distances'][0]==d['distances'][1]))
    if len(rows)!=len(outputs):raise ValueError('Unassigned transcript')
    write_jsonl(dest/'utterances.jsonl',rows)
    f=pd.DataFrame(rows)
    conditions={'all':f,'absent from dev':f[~f.source_seen_in_dev],'initial SC miss':f[f.initially_SC_missed]}
    bins=['0','0–25','25–50','50–75','75–100']
    f['overlap_bin']=pd.cut(f.overlap_ratio,bins=[-1e-7,0,.25,.5,.75,1+1e-7],labels=bins)
    if f.overlap_bin.isna().any():raise ValueError('Invalid overlap fraction')
    conditions.update({str(k):x for k,x in f.groupby('overlap_bin',observed=True)})
    cells={name:stats(data) for name,data in conditions.items() if len(data)}
    if scope=='all':
        fig,ax=plt.subplots(figsize=(6.2,2.8),layout='constrained')
        for i,name in enumerate(bins):
            cell=cells[name];delta=100*(cell['selected_errors']-cell['raw_errors'])/cell['reference_words']
            lo,hi=100*np.array(cell['delta_vs_raw_CI95'])
            ax.errorbar(i-.09,delta,yerr=[[max(0,delta-lo)],[max(0,hi-delta)]],fmt='o',ms=4,color='#276e83',capsize=2.2,label='Raw transcript choice (95% interval)' if i==0 else None)
            ref=100*(cell['oracle_errors']-cell['raw_errors'])/cell['reference_words']
            ax.scatter(i+.09,ref,s=23,marker='D',color='#9b5367',label='Reference output choice' if i==0 else None,zorder=3)
        ax.axhline(0,color='#626970',lw=.8,ls='--')
        ax.set_xticks(range(len(bins)),[k+'\n'+f"n={cells[k]['n']:,}" for k in bins])
        ax.set_xlabel('Reference overlap in the utterance (%)');ax.set_ylabel('WER change vs. raw (pp)')
        ax.legend(loc='best',fontsize=7,frameon=False);ax.grid(axis='y',alpha=.18)
        save(fig,'spatialnet_full_transcript_consistency','All 4,479 supplied test utterances from 54 LibriCSS recordings, with reference overlap measured on each utterance. Dots choose between both 1,000-update SpatialNet streams by minimum distance to the raw microphone transcript. Diamonds choose the lower-edit stream using the target reference. Paired 95% intervals resample the parent sessions. The frozen recognizer and supplied segment boundaries are shared. An oracle-selected output is an upper bound on output choice.',pd.DataFrame([dict(condition=k,**v) for k,v in cells.items()]))
    result=dict(conditions=cells,scope=scope,results_sha256=digest(dest/'utterances.jsonl'),
        decisions_sha256=digest(dest/'decisions.jsonl'),reference_source_sha256=digest(src/'utterances.jsonl'),
        scorer_sha256=digest(__file__),interval='2000 parent-session resamples; seed 2026. Conditions on realized held-out recordings.',
        time_scope='CPU word-distance selection alone. Raw ASR, separation and ASR on two separated streams are additional and have their own measured stages.')
    bind(dest/'summary.json',result)
    print(scope,cells['all'],flush=True)


if __name__=='__main__':
    for sample in ['first','all']:evaluate(sample)
