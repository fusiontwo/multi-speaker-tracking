"""Frozen new-meeting baselines, same ASR/GSS across diarizers. No GT in inference."""
import sys,json,time,resource
from pathlib import Path
import numpy as np
import soundfile as sf
R=Path(__file__).resolve().parents[1];B=R.parents[1];sys.path.insert(0,str(B/'src'))
from motivation.models import Models,gss_extract
from motivation.metrics import errors,diarization_metrics,vad_metrics,cpwer,activity
from motivation.real import match_words,assign_words

def merge(intervals):
 out=[]
 for a,b in sorted(tuple(i) for i in intervals):
  if out and a<=out[-1][1]:out[-1][1]=max(b,out[-1][1])
  else:out.append([a,b])
 return out

def score(s,diar,words):
 dm=diarization_metrics(s['diar_reference'],diar,s['duration']);txt=match_words(s['segments'],words,dm['mapping'])
 pred,_=activity(diar,s['duration']);union=pred.any(0);rows=[]
 for u in s['segments']:
  a=int(u['start']*100);b=int(np.ceil(u['end']*100));cov=float(union[a:b].mean()) if b>a else 0
  rows.append(dict(**u,coverage=cov,**errors(u['text'],txt[u['id']]),hypothesis=txt[u['id']]))
 # Exact lexical UEM: exclude boundary utterances and recursively any crossing ref.
 # Excluded intervals are known only to the scorer, never to inference.
 excluded=merge([(x['start'],x['end']) for x in s['boundary_segments']]);keep=s['segments']
 while True:
  dropped=[u for u in keep if any(u['start']<b and u['end']>a for a,b in excluded)]
  if not dropped:break
  keep=[u for u in keep if u not in dropped];excluded=merge(excluded+[(u['start'],u['end']) for u in dropped])
 scored_words=[w for w in words if not any(a<=(w['start']+w['end'])/2<=b for a,b in excluded)]
 cp=cpwer(keep,scored_words)
 return dict(diar_metrics=dm,rows=rows,cpwer=cp,lexical_excluded_intervals=excluded,lexical_reference_count=len(keep),lexical_hypothesis_count=len(scored_words))

def main():
 scenes=json.loads((R/'data/scenes.json').read_text());out=R/'results/baselines';out.mkdir(exist_ok=True)
 model=Models(diarize=True)
 for s in scenes:
  x,sr=sf.read(s['audio'],dtype='float32',always_2d=True)
  for variant in ['legacy','strong']:
   dest=out/f'{s["id"]}_{variant}.json'
   if dest.exists():continue
   if variant=='legacy':diar,vad,dt=model.diarize(x[:,0])
   else:
    d=json.loads((R/f'results/diarizen/{s["id"]}.json').read_text());diar=d['diar'];dt=d['seconds'];vad=[dict(start=a,end=b) for a,b in merge([(d['start'],d['end']) for d in diar])]
   words=[];segs=[]
   for i,d in enumerate(diar):
    if d['end']-d['start']<.2:continue
    a=max(0,d['start']);b=min(s['duration'],d['end'])
    y,cost=gss_extract(x,diar,d['speaker'],a,b)
    rec=model.transcribe(y)
    for w in rec['words']:w.update(start=w['start']+a,end=w['end']+a,speaker=d['speaker'])
    words.extend(rec['words']);segs.append(dict(**d,gss_seconds=cost,asr=rec))
    if i%20==0:print(s['id'],variant,i,len(diar),flush=True)
   result=dict(scene=s['id'],variant=variant,diar=diar,vad=vad,diar_seconds=dt,segments=segs,words=words,baseline_seconds=dt+sum(z['gss_seconds']+z['asr']['seconds'] for z in segs),**score(s,diar,words))
   dest.write_text(json.dumps(result,indent=2));print('SAVED',s['id'],variant,result['cpwer']['cpwer'],flush=True)
if __name__=='__main__':main()
