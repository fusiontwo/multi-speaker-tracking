import sys,json
from pathlib import Path
import numpy as np
import soundfile as sf
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R.parents[1]/'src'))
from motivation.models import Models,gss_extract
from run_baselines import score
scenes=json.loads((R/'data/replay_three_v2_scenes.json').read_text());assert len(scenes)==9
model=Models(diarize=True);out=R/'results/replay_baselines';out.mkdir(exist_ok=True)
for s in scenes:
 x,sr=sf.read(s['audio'],dtype='float32',always_2d=True)
 for variant in ['legacy16','strong16','strong4','legacy16norm','strong16norm','strong4norm']:
  p=out/f'{s["id"]}_{variant}.json'
  if p.exists():continue
  wave=x*(.2/(np.max(abs(x))+1e-12)) if variant.endswith('norm') else x
  xx=wave if '16' in variant else wave[:,[0,3,12,15]]
  if variant.startswith('legacy'):diar,vad,dt=model.diarize(wave[:,0])
  else:
   d=json.loads((R/f'results/replay_diarizen/{s["id"]}.json').read_text());diar=d['diar'];dt=d['seconds']
  segs=[];words=[]
  for q in diar:
   a=max(0,q['start']);z=min(s['duration'],q['end'])
   if z-a<.2:continue
   y,cost=gss_extract(xx,diar,q['speaker'],a,z);rec=model.transcribe(y)
   for w in rec['words']:w.update(start=w['start']+a,end=w['end']+a,speaker=q['speaker'])
   words.extend(rec['words']);segs.append(dict(**q,gss_seconds=cost,asr=rec))
  result=dict(scene=s['id'],variant=variant,concurrent=s['concurrent'],rotation=s['rotation'],diar=diar,segments=segs,words=words,seconds=dt+sum(q['gss_seconds']+q['asr']['seconds'] for q in segs),**score(s,diar,words))
  p.write_text(json.dumps(result,indent=2));print(s['id'],variant,result['cpwer']['cpwer'],flush=True)
