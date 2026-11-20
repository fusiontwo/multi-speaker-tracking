"""Natural-meeting screening. Every oracle is tagged; cache by scene and stage."""
import argparse
import json
import resource
import time
from pathlib import Path
import numpy as np
import soundfile as sf
from .common import ROOT,dump,provenance
from .models import Models,gss_extract
from .metrics import errors,diarization_metrics,vad_metrics

def assign_words(words,diar):
    for w in words:
        mid=(w['start']+w['end'])/2
        candidates=[s for s in diar if s['start']<=mid<=s['end']]
        w['speaker']=candidates[0]['speaker'] if candidates else 'unassigned'
    return words

def match_words(ref,words,mapping):
    """Each hypothesis word assigned at most once, using time and speaker only."""
    out={s['id']:[] for s in ref}
    for w in words:
        mid=(w['start']+w['end'])/2
        candidates=[s for s in ref if s['start']-.1<=mid<=s['end']+.1 and s['speaker']==mapping.get(w.get('speaker'))]
        if candidates:
            target=min(candidates,key=lambda s:abs((s['start']+s['end'])/2-mid))
            out[target['id']].append(w['word'])
    return {k:' '.join(v) for k,v in out.items()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=8);p.add_argument('--stage',choices=['baseline','recovery'],default='baseline');a=p.parse_args()
    scenes=json.loads((ROOT/'data/icsi/scenes.json').read_text())[:a.limit]
    model=Models(diarize=a.stage=='baseline');out=ROOT/'results/real';out.mkdir(exist_ok=True)
    # Warm-up on real input, discarded and separately recorded, not charged per segment.
    x,_=sf.read(scenes[0]['audio'],dtype='float32',always_2d=True);warm=model.transcribe(x[:16000,0]);dump(out/f'warmup_{a.stage}.json',warm)
    for scene in scenes:
        dest=out/f'{scene["id"]}_{a.stage}.json'
        if dest.exists(): print('cached',dest.name,flush=True);continue
        x,sr=sf.read(scene['audio'],dtype='float32',always_2d=True);t=time.perf_counter()
        if a.stage=='baseline':
            diar,vad,dt=model.diarize(x[:,0]); dm=diarization_metrics(scene['segments'],diar,scene['duration'])
            raw=model.transcribe(x[:,0],vad=True);assign_words(raw['words'],diar)
            enh_words=[];gss_segments=[]
            for j,s in enumerate(diar):
                if s['end']-s['start']<.2:continue
                y,cost=gss_extract(x,diar,s['speaker'],s['start'],s['end'])
                r=model.transcribe(y)
                for w in r['words']:
                    w['start']+=s['start'];w['end']+=s['start'];w['speaker']=s['speaker']
                enh_words.extend(r['words']);gss_segments.append(dict(**s,gss_seconds=cost,asr=r))
                if j%20==0:print(scene['id'],'predicted GSS',j,'/',len(diar),flush=True)
            maps={name:match_words(scene['segments'],words,dm['mapping']) for name,words in [('raw',raw['words']),('gss',enh_words)]}
            rows=[]
            for s in scene['segments']:
                covered=sum(max(0,min(s['end'],v['end'])-max(s['start'],v['start'])) for v in vad)
                cov=min(1,covered/(s['end']-s['start']))
                row=dict(**s,vad_coverage=cov,detected=int(cov>=.5))
                for name in maps: row[name]=dict(text=maps[name][s['id']],**errors(s['text'],maps[name][s['id']]))
                row['failure_type']='vad_miss' if cov<.5 else ('unrecovered_speaker_or_lexical_deletion' if row['gss']['empty'] else ('lexical_error_or_attribution' if not row['gss']['success'] else 'success'))
                rows.append(row)
            result=dict(scene=scene['id'],provenance=provenance({'stage':a.stage,'gss':'20+1 iterations, 4 table microphones, no WPE','clustering':'SpeechBrain spectral, p=.3, 1..10 speakers, eigengap, 3s / 1.5s windows'}),
                diar=diar,diar_metrics=dm,vad=vad,vad_metrics=vad_metrics(scene['segments'],vad,scene['duration']),
                diar_seconds=dt,raw=raw,gss_segments=gss_segments,rows=rows,
                baseline_seconds=dt+sum(s['gss_seconds']+s['asr']['seconds'] for s in gss_segments),
                wall_seconds=time.perf_counter()-t,peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        else:
            base=json.loads((out/f'{scene["id"]}_baseline.json').read_text());rows=[]
            for j,s in enumerate(base['rows']):
                cache=out/'actions'/f'{s["id"]}.json'
                if cache.exists():rows.append(json.loads(cache.read_text()));continue
                # Same padding for every local action; exact reference timing is oracle input.
                start=max(0,s['start']-.15);end=min(len(x)/sr,s['end']+.15)
                clip=x[int(start*sr):int(end*sr)]
                actions={}
                for ch in range(x.shape[1]):
                    r=model.transcribe(clip[:,ch]);actions[f'local_ch{ch}']=dict(**r,**errors(s['text'],r['text']),oracle='timing')
                y,cost=gss_extract(x,scene['segments'],s['speaker'],start,end)
                r=model.transcribe(y);r['seconds']+=cost
                actions['oracle_speaker_gss']=dict(**r,**errors(s['text'],r['text']),oracle='timing+all_speaker_activity',gss_seconds=cost)
                row=dict(id=s['id'],scene=scene['id'],speaker=s['speaker'],actions=actions)
                dump(cache,row);rows.append(row)
                if j%10==0:print(scene['id'],'oracle actions',j,'/',len(base['rows']),flush=True)
            result=dict(scene=scene['id'],provenance=provenance({'stage':a.stage,'oracle_action_set':['local_ch0','local_ch1','local_ch2','local_ch3','oracle_speaker_gss']}),rows=rows,wall_seconds=time.perf_counter()-t,peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        dump(dest,result);print('saved',dest,flush=True)

if __name__=='__main__': main()
