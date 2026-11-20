import json,time
from pathlib import Path
import numpy as np
import soundfile as sf
R=Path(__file__).resolve().parents[1];inputs=[];labels=[];scenes=json.loads((R/'data/scenes.json').read_text())
for s in scenes:
 p=R/f'results/candidates/{s["id"]}.json'
 if not p.exists():raise FileNotFoundError(p)
 v=json.loads(p.read_text());b=json.loads((R/f'results/baselines/{s["id"]}_strong.json').read_text());x,sr=sf.read(s['audio']);t0=time.perf_counter()
 n=int(s['duration']*100);vad=np.zeros((len(v['channel_vad']),n));dia=np.zeros(n)
 for ch,vs in enumerate(v['channel_vad']):
  for q in vs:vad[ch,int(q['start']*100):int(q['end']*100)]=1
 for q in b['diar']:dia[max(0,int(q['start']*100)):min(n,int(q['end']*100))]=1
 for i,a in enumerate(np.arange(0,s['duration'],2.)):
  z=min(a+2,s['duration']);lo=int(a*100);hi=int(z*100);vv=vad[:,lo:hi];dd=dia[lo:hi];wave=x[int(a*sr):int(z*sr)]
  cov=vv.mean(1);feat=[float(dd.mean()),float(vv.max(0).mean()),float((vv.max(0)*(1-dd)).mean()),float(cov.std()),float(np.log10(np.mean(wave**2)+1e-12))]
  ctx=[dict(start=round(q['start'],2),end=round(q['end'],2),speaker=q['speaker'],text=q['asr']['text']) for q in b['segments'] if q['end']>max(0,a-15) and q['start']<z]
  ident=f'{s["id"]}_tile{i:03}'
  inputs.append(dict(id=ident,scene=s['id'],meeting=s['meeting'],start=float(a),end=float(z),features=feat,context=ctx,acoustic_score=feat[2]+.05*feat[1]))
  refs=[u for u in b['rows'] if a<=(u['start']+u['end'])/2<z]
  labels.append(dict(id=ident,empty_matched_target=int(any(u['empty'] for u in refs)),timing_miss_target=int(any(u['coverage']<.5 for u in refs)),short_empty_target=int(any(u['empty'] and u['end']-u['start']<=1 for u in refs)),reference_ids=[u['id'] for u in refs]))
 v['feature_seconds']=time.perf_counter()-t0;p.write_text(json.dumps(v,indent=2))
(R/'data/candidate_inputs.json').write_text(json.dumps(inputs,indent=2));(R/'data/candidate_evaluation_labels.json').write_text(json.dumps(labels,indent=2))
print('tiles',len(inputs),'empty targets',sum(x['empty_matched_target'] for x in labels),'timing targets',sum(x['timing_miss_target'] for x in labels))
