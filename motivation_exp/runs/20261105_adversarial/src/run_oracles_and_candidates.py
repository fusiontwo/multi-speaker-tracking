import sys,json,time
from pathlib import Path
import numpy as np
import soundfile as sf
R=Path(__file__).resolve().parents[1];B=R.parents[1];sys.path.insert(0,str(B/'src'))
from motivation.models import Models,gss_extract
from motivation.metrics import errors,activity
model=Models(diarize=False);out=R/'results/oracles';out.mkdir(exist_ok=True);cdir=R/'results/candidates';cdir.mkdir(exist_ok=True)
for s in json.loads((R/'data/scenes.json').read_text()):
 x,sr=sf.read(s['audio'],dtype='float32',always_2d=True)
 p=cdir/f'{s["id"]}.json'
 if not p.exists():
  va=[];cost=[]
  for ch in range(x.shape[1]):
   v,t=model.vad(x[:,ch]);va.append(v);cost.append(t)
  p.write_text(json.dumps(dict(scene=s['id'],channel_vad=va,channel_seconds=cost,oracle=False),indent=2))
 # Timing/speaker interventions only in this explicitly oracle directory.
 base=json.loads((R/f'results/baselines/{s["id"]}_strong.json').read_text());byid={r['id']:r for r in base['rows']}
 for j,u in enumerate(s['segments']):
  p=out/f'{u["id"]}.json'
  if p.exists():continue
  a=max(0,u['start']-.15);b=min(s['duration'],u['end']+.15);actions={}
  for ch in range(x.shape[1]):
   r=model.transcribe(x[int(a*sr):int(b*sr),ch]);actions[f'gt_timing_ch{ch}']=dict(**r,**errors(u['text'],r['text']))
  # Same crop and GSS backend; predicted versus reference speaker activity.
  mp=base['diar_metrics']['mapping'];pred=[p for p,r in mp.items() if r==u['speaker']]
  if pred:
   y,t=gss_extract(x,base['diar'],pred[0],a,b);r=model.transcribe(y);r['seconds']+=t;actions['gt_timing_pred_activity_gss']=dict(**r,**errors(u['text'],r['text']),oracle='timing+scorer_matched_identity; NOT pure timing')
  y,t=gss_extract(x,s['diar_reference'],u['speaker'],a,b);r=model.transcribe(y);r['seconds']+=t;actions['gt_timing_gt_activity_gss']=dict(**r,**errors(u['text'],r['text']))
  p.write_text(json.dumps(dict(id=u['id'],scene=s['id'],speaker=u['speaker'],baseline=byid[u['id']],actions=actions,oracle=True),indent=2))
  if j%10==0:print('ORACLE',s['id'],j,len(s['segments']),flush=True)
