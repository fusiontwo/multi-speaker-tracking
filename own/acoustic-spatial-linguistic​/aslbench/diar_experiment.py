import argparse
import dataclasses
import json
import time
from pathlib import Path
import numpy as np
from .common import SR,load_manifest,load_audio,dump,safe_id,progress,normalize,fingerprint
from .models import AcousticModels,cluster_windows
from .metrics import diarization,wer

def assign_words(words,segments):
    out=[]
    for word in words:
        votes={}
        for seg in segments:
            overlap=max(0,min(word['end'],seg['end'])-max(word['start'],seg['start']))
            if overlap:votes[seg['speaker']]=votes.get(seg['speaker'],0)+overlap
        if votes: speaker=max(votes,key=votes.get)
        elif segments:speaker=min(segments,key=lambda s:min(abs(word['start']-s['end']),abs(word['end']-s['start'])))['speaker']
        else:speaker='unassigned'
        related=[s for s in segments if s['speaker']==speaker]
        best=max(related,key=lambda s:max(0,min(word['end'],s['end'])-max(word['start'],s['start']))) if related else {}
        out.append(dict(word,speaker=speaker,embedding_margin=best.get('embedding_margin'),embedding_top1_cosine=best.get('embedding_top1_cosine')))
    return out

def cp_scores(row,words):
    import meeteval
    from utils.text_norm_whisper_like import get_txt_norm
    norm=get_txt_norm('chime8')
    ref=meeteval.io.SegLST([dict(session_id=row['id'],speaker=s['speaker'],start_time=s['start'],
        end_time=s['end'],words=norm(s['text'])) for s in row['segments']])
    hyp=meeteval.io.SegLST([dict(session_id=row['id'],speaker=w['speaker'],start_time=w['start'],
        end_time=w['end'],words=norm(w['word'])) for w in words if norm(w['word'])])
    if not len(hyp):hyp=meeteval.io.SegLST([dict(session_id=row['id'],speaker='unassigned',start_time=0.,end_time=0.,words='')])
    from .scoring import cp_and_tcp
    cp,tcp=cp_and_tcp(ref,hyp)
    per_speaker=[]
    for reference_speaker,hypothesis_speaker in cp.assignment:
        if reference_speaker is None:continue
        text=' '.join(norm(s['text']) for s in sorted(row['segments'],key=lambda s:s['start']) if s['speaker']==reference_speaker)
        estimate=' '.join(norm(w['word']) for w in sorted(words,key=lambda w:w['start']) if w['speaker']==hypothesis_speaker)
        per_speaker.append(dict(speaker=reference_speaker,hypothesis_speaker=hypothesis_speaker,**wer(text,estimate)))
    eligible=sorted((s['wer'] for s in per_speaker if s['n_words']>=50 and s['wer'] is not None),reverse=True)
    return dict(cpwer=dataclasses.asdict(cp),per_speaker_cpwer=per_speaker,
                worst_speaker_wer=max(eligible) if eligible else None,
                worst_performance_quintile_mean_wer=float(np.mean(eligible[:max(1,int(np.ceil(len(eligible)*.2)))])) if eligible else None,
                worst_speaker_minimum_words=50,
                tcpwer=dataclasses.asdict(tcp),
                high_speaker_count_scoring='Same MeetEval preprocessing/edit distances/Hungarian objective; direct assigned-pair sum for >20 labels; no predicted speaker is dropped or merged.',
                scoring_note='CHiME-8 official text normalizer; meeteval cpWER/tcpWER; 5-second collar. Known-count condition is oracle. Report dataset release and device scope alongside the score.')

def run(args):
    rows=load_manifest(args.dataset,args.split,getattr(args,'manifest',None))
    if args.device_policy=='one_mc_per_meeting':
        selected={}
        for r in rows:
            group=r['metadata'].get('meeting_id',r['id'])
            if len(r['channel_ids'])>1 and group not in selected:selected[group]=r
        rows=list(selected.values())
    if args.limit:rows=rows[:args.limit]
    out=Path(args.output);cfg=vars(args);fid=fingerprint(cfg)
    dump(out/'protocol.json',dict(**cfg,fingerprint=fid,n_recordings=len(rows),known_count_is_oracle=True,
         vad='silero default',embedding='speechbrain/spkrec-ecapa-voxceleb',window=3.,hop=1.5,
         threshold_rule='fixed cosine-distance .65, selected before this run; no test tuning',
         primary='Exact interval DER, collar=0, overlap included',
         capability='One active speaker per interval; expected overlap miss is measured, not hidden.',
         reference_status=rows[0]['metadata'].get('reference_status','released reference annotations')))
    models=AcousticModels(asr=True,embedding=True)
    for r in rows:
        dest=out/safe_id(r['id']); result=dest/'result.json'
        if result.exists():
            if json.loads(result.read_text()).get('fingerprint')!=fid:raise RuntimeError('Stale diarization cache')
            continue
        progress('diarization',dataset=args.dataset,session=r['id'],event='start')
        x=load_audio(r,mono=True)[:,0];duration=len(x)/SR
        if args.seconds:
            duration=min(duration,args.seconds);x=x[:round(duration*SR)]
            r=dict(r,segments=[s for s in r['segments'] if s['end']<=duration])
        predictions={};scores={};cost={}
        for name,n in [('unknown',None),('known',len({s['speaker'] for s in r['segments']}))]:
            preds,meta=cluster_windows(models,x,n_speakers=n)
            predictions[name]=preds;cost[name]=meta;scores[name]=diarization(r['segments'],preds,duration)
        transcript=models.transcribe(x)
        words={name:assign_words(transcript['words'],pred) for name,pred in predictions.items()}
        dump(dest/'hypotheses.json',dict(diarization=predictions,words=words,asr=transcript))
        for name in words:scores[name].update(cp_scores(r,words[name]))
        dump(result,dict(fingerprint=fid,dataset=args.dataset,split=args.split,session=r['id'],
            cluster=r['metadata'].get('meeting_id',r['id']),audio_seconds=duration,
            metrics=scores,costs=cost,asr_seconds=transcript['seconds']))
        progress('diarization',session=r['id'],event='done',der=scores['unknown']['der'])
    completed=sum((out/safe_id(r['id'])/'result.json').is_file() for r in rows)
    if completed!=len(rows):raise RuntimeError('Incomplete diarization result set')
    dump(out/'completion.json',dict(status='completed',expected=len(rows),completed=completed))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['notsofar','mcorec','wolf'],default='notsofar')
    p.add_argument('--manifest')
    p.add_argument('--split',choices=['train','dev','test'],default='dev');p.add_argument('--output',required=True)
    p.add_argument('--device-policy',choices=['all','one_mc_per_meeting'],default='all')
    p.add_argument('--limit',type=int);p.add_argument('--seconds',type=float)
    run(p.parse_args())
