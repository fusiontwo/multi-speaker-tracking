"""Relate the same recognized words to four independently frozen diarization outputs."""
import argparse
from bisect import bisect_right
from collections import Counter,defaultdict
from dataclasses import asdict
from functools import lru_cache
import gzip
import json
from pathlib import Path
import sys
import time

import meeteval
from meeteval.wer.wer.time_constrained import align
import numpy as np
import pandas as pd

from evaluation.intervals import by_speaker
from evaluation.io import digest,read_jsonl
from experiments.figures import plt,save

M=Path('results/metrics');OUT=M/'notsofar_timed_asr'
CFG=Path('configs/notsofar_timed_asr.json')
sys.path.insert(0,str(Path('vendor/notsofar_challenge').resolve()))
from utils.text_norm_whisper_like import get_txt_norm

NORMALIZE=lru_cache(maxsize=32768)(get_txt_norm('chime8'))


def assign_words(words,segments):
    merged=by_speaker(segments)
    lookup={s:([a for a,_ in v],[b for _,b in v]) for s,v in sorted(merged.items())}
    choices=[]
    for w in words:
        wt=(w['start_time'],w['end_time']);best=0.;speaker='unassigned'
        for s,(starts,ends) in lookup.items():
            a=bisect_right(ends,wt[0]);over=0.
            while a<len(starts) and starts[a]<wt[1]:
                over+=min(ends[a],wt[1])-max(starts[a],wt[0]);a+=1
            if over>best:speaker=s;best=over
        choices.append(dict(w,speaker=speaker))
    return choices


def timed_reference(session):
    output=[]
    for u in session['utterances']:
        for token,start,end in u.get('word_timing',[]):
            for word in NORMALIZE(token).split():
                output.append(dict(session_id=session['session'],speaker=u['speaker'],words=word,
                    start_time=float(start),end_time=float(end),utterance_id=u['utterance_id']))
    return sorted(output,key=lambda r:r['start_time'])


def score(ref,hyp):
    rs=meeteval.io.SegLST(ref);hs=meeteval.io.SegLST(hyp);sid=ref[0]['session_id']
    if not hyp:hs=meeteval.io.SegLST([dict(session_id=sid,speaker='unassigned',words='',start_time=0.,end_time=0.)])
    cp=meeteval.wer.cpwer(rs,hs)[sid]
    tcp=meeteval.wer.tcpwer(rs,hs,collar=5.,hyp_pseudo_word_timing='none',ref_pseudo_word_timing='none')[sid]
    totals=Counter();per=defaultdict(Counter);inserted=[]
    for true_id,est_id in tcp.assignment:
        target=[w for w in ref if w['speaker']==true_id];stream=[w for w in hyp if w['speaker']==est_id]
        if not target:pairs=[(None,w) for w in stream]
        elif not stream:pairs=[(w,None) for w in target]
        else:pairs=align(meeteval.io.SegLST(target),meeteval.io.SegLST(stream),collar=5.,style='seglst',
                         reference_pseudo_word_level_timing='none',hypothesis_pseudo_word_level_timing='none')
        for a,b in pairs:
            if a is None:
                inserted.append((b['words'],b['start_time'],b['end_time'],est_id));totals['insertions']+=1;continue
            kind='deletions' if b is None else 'correct' if a['words']==b['words'] else 'substitutions'
            per[a['utterance_id']][kind]+=1;totals[kind]+=1
    if (sum(totals[k] for k in ['deletions','substitutions','insertions'])!=tcp.errors or
        sum(totals[k] for k in ['correct','deletions','substitutions'])!=tcp.length or cp.length!=tcp.length):
        raise ValueError('MeetEval speaker-mapped alignment and utterance denominator disagree')
    return dict(cpWER=asdict(cp),tcpWER=asdict(tcp),token_support=dict(totals),unassigned_words=sum(v['speaker']=='unassigned' for v in hyp)),per,inserted


def write_compressed(path,rows):
    with gzip.open(path,'wt',encoding='utf8') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')


def score_meeting(folder,session,profiles,char):
    done=folder/'word_scores.json'
    if done.exists():
        current=json.loads(done.read_text())
        if digest(__file__)!=current['source_sha256'] or digest(folder/'ctm.jsonl')!=current['hypothesis_sha256']:raise ValueError('Frozen word scorer changed')
        return
    ref=timed_reference(session);hyp=[];sid=session['session']
    for item in read_jsonl(folder/'ctm.jsonl'):
        for word in NORMALIZE(item['word']).split():
            hyp.append(dict(session_id=sid,start_time=item['start'],end_time=item['end'],words=word,speaker='mix'))
    if not ref:raise ValueError('Missing evaluation transcript')
    cohort={};records=[];all_fp=[];baseline_words=Counter(w['utterance_id'] for w in ref)
    diarization={}
    for name,s in profiles.items():
        t=time.perf_counter()
        if name=='single_stream':words=hyp
        else:words=assign_words(hyp,s)
        metric,aligned,fp=score(ref,words)
        metric['attribution_and_scoring_seconds']=time.perf_counter()-t
        metric['speakers_assigned']=len({w['speaker'] for w in words})
        cohort[name]=metric;diarization[name]=words
        for u in session['utterances']:
            key=u['utterance_id']
            if key not in baseline_words:continue
            tcounts=aligned.get(key,{})
            n=baseline_words[key];counts={k:tcounts.get(k,0) for k in ('correct','deletions','substitutions')}
            if n!=sum(counts.values()):raise ValueError('Incomplete utterance lexical allocation')
            c=char[key]
            records.append(dict(dataset='notsofar',session=sid,recording=json.loads((folder/'complete.json').read_text())['device'],
                utterance=key,reference_speaker=u['speaker'],start=u['start'],end=u['end'],duration=u['duration'],
                total_speaker_count=c['total_speaker_count'],concurrent_speaker_count=c['concurrent_speaker_count'],
                speaker_total_speaking_duration=c['speaker_total_speaking_duration'],overlap_duration=c['overlap_duration'],overlap_ratio=c['overlap_ratio'],
                model=name,reference_words=n,**counts,all_reference_words_correct=counts['correct']==n,
                temporal_word_hypothesis=str(folder/'assigned_words.jsonl.gz'),spatial_metadata=c['spatial_metadata'],
                insertion_assignment=None,activity_miss=None))
        all_fp.extend(dict(model=name,word=w,start=a,end=b,predicted_speaker=speaker) for w,a,b,speaker in fp)
    write_compressed(folder/'utterance_word_errors.jsonl.gz',records)
    write_compressed(folder/'insertions.jsonl.gz',all_fp)
    write_compressed(folder/'assigned_words.jsonl.gz',(dict(profile=name,**w) for name,ws in diarization.items() for w in ws))
    receipts={k:digest(folder/k) for k in ['utterance_word_errors.jsonl.gz','insertions.jsonl.gz','assigned_words.jsonl.gz']}
    p=done.with_suffix('.tmp');p.write_text(json.dumps(dict(session=sid,conditions=cohort,utterances=len(baseline_words),ref_words=len(ref),recognized_words=len(hyp),
        reference_sha256=session['annotation_sha256'],hypothesis_sha256=digest(folder/'ctm.jsonl'),source_sha256=digest(__file__),files=receipts),indent=2)+'\n');p.replace(done)


def summarize(dest,sids,profiles,split):
    summary=[];table=[];measurements=[];hashes={}
    for sid in sids:
        folder=dest/sid;record=folder/'word_scores.json';hashes[sid]=digest(record);r=json.loads(record.read_text());timing=json.loads((folder/'complete.json').read_text())
        measurements.append(timing)
        for profile in profiles:
            cell=r['conditions'][profile];row=dict(meeting=sid,profile=profile,ref_words=cell['cpWER']['length'],unassigned_words=cell['unassigned_words'])
            for k in ('cpWER','tcpWER'):row.update({k+'_'+v:cell[k][v] for v in ['errors','substitutions','insertions','deletions']})
            table.append(row)
    df=pd.DataFrame(table);df.to_csv(dest/'meeting_scores.csv',index=False)
    for profile,g in df.groupby('profile'):
        for k in ['cpWER','tcpWER']:
            vals=g[[k+'_errors','ref_words']].to_numpy()
            z=vals[np.random.default_rng(2026).integers(0,len(vals),(2000,len(vals)))].sum(1)
            summary.append(dict(profile=profile,metric=k,meetings=len(g),words=int(vals[:,1].sum()),errors=int(vals[:,0].sum()),
                rate=vals[:,0].sum()/vals[:,1].sum(),meeting_CI95=np.quantile(z[:,0]/z[:,1],[.025,.975]).tolist()))
    if split=='test':
        fig,ax=plt.subplots(figsize=(6.4,2.9),layout='constrained')
        for i,profile in enumerate(profiles):
            for dx,k,col,marker in [(-.1,'cpWER','#797580','o'),(.1,'tcpWER','#226e80','D')]:
                a=next(z for z in summary if z['profile']==profile and z['metric']==k);v=100*a['rate'];lo,hi=100*np.array(a['meeting_CI95'])
                ax.errorbar(i+dx,v,yerr=[[max(0,v-lo)],[max(0,hi-v)]],fmt=marker,color=col,capsize=2,ms=4,label=k if i==0 else None)
        ax.set_xticks(range(len(profiles)),['Single\nstream','TA','Hybrid\nα=1','Hybrid\nα=2','EDA','Reference\nactivity'])
        ax.set_ylabel('Speaker-attributed word error (%)');ax.grid(axis='y',alpha=.18);ax.legend(ncols=2,frameon=False,fontsize=7)
        save(fig,'notsofar_word_attribution','One fixed microphone and cross-corpus BLSTM/Kaldi recognizer per NOTSOFAR test meeting. The same continuous-time best-path words were assigned to speaker streams using four local 150-epoch diarizers, no diarizer, or supplied reference activity. Every interval retains its Kaldi 10 ms frame clock. Paired conditions use a 5 s tcpWER collar and word-wise CHiME8 normalization. Error bars resample meetings. The reference-activity profile has oracle timing and labels.',df)
    result=dict(scope='Cross-corpus continuous raw ASR. Supplied original reference word timings. Reference activity is an oracle. A word-trace insertion is retained at its actual time and is not forced onto any reference utterance.',meetings=len(sids),
        profiles=profiles,conditions=summary,receipts=hashes,table_sha256=digest(dest/'meeting_scores.csv'),scorer_sha256=digest(__file__),
        asr_seconds=sum(t['seconds'] for t in measurements),audio_seconds=sum(t['source_seconds'] for t in measurements),code='official MeetEval, original Kaldi path, 5 s collar')
    (dest/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    (dest/'scoring_complete.json').write_text(json.dumps(dict(meetings=len(sids),summary_sha256=digest(dest/'summary.json')))+'\n')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['dev','test'],default='test');ap.add_argument('--watch',action='store_true');a=ap.parse_args()
    dest=OUT/a.split;protocol=json.loads((dest/'protocol.json').read_text());sids=sorted(protocol['devices'])
    eligible={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='notsofar' and s['split']==a.split}
    char={r['utterance_id']:r for r in read_jsonl('results/failure_analysis/ground_truth_utterances.jsonl') if r['dataset']=='notsofar' and r['split']==a.split}
    profiles=json.loads(CFG.read_text())['profiles'] if a.split=='test' else ['single_stream','reference_activity']
    frozen={}
    for name in profiles:
        if name in ('single_stream','reference_activity'):continue
        frozen[name]={r['session']:r for r in read_jsonl(M/'beyond_der_local'/name/'notsofar/predictions.jsonl')}
        if any(v['recording']!=protocol['devices'][sid] for sid,v in frozen[name].items()):raise ValueError('Some diarizers used different devices')
    while True:
        num=0
        for sid in sids:
            folder=dest/sid
            if not (folder/'complete.json').exists():continue
            s=eligible[sid]
            choices={n:(s['utterances'] if n=='reference_activity' else [] if n=='single_stream' else frozen[n][sid]['segments']) for n in profiles}
            score_meeting(folder,s,choices,char);num+=1
        if num==len(sids):
            summarize(dest,sids,profiles,a.split);return
        if not a.watch:raise ValueError('Still missing timed ASR outputs')
        time.sleep(30)


if __name__=='__main__':main()
