"""Finite deployable action bank on predicted segments; no reference-timed crops."""
import sys,json,time,resource
from pathlib import Path
import numpy as np
import soundfile as sf
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R.parents[1]/'src'))
from motivation.models import Models,gss_extract
def main():
 model=Models(diarize=False);out=R/'results/action_table';out.mkdir(exist_ok=True)
 for s in json.loads((R/'data/scenes.json').read_text()):
  x,sr=sf.read(s['audio'],dtype='float32',always_2d=True)
  b=json.loads((R/f'results/baselines/{s["id"]}_strong.json').read_text())
  for i,d in enumerate(b['segments']):
   ident=f'{s["id"]}_pred{i:03}';p=out/f'{ident}.json'
   if p.exists():continue
   t=time.perf_counter();a=max(0,d['start']);z=min(s['duration'],d['end']);clip=x[int(a*sr):int(z*sr)]
   energy=np.mean(clip**2,axis=0);chs=np.argsort(-energy).tolist()
   overlap=sum(max(0,min(z,q['end'])-max(a,q['start'])) for q in b['diar'] if q['speaker']!=d['speaker'])/max(z-a,1e-6)
   feat=[z-a,d['asr']['avg_logprob'],d['asr']['no_speech_prob'],len(d['asr']['words'])/max(z-a,.01),float(overlap),float(np.log10(energy.mean()+1e-12)),float(energy.max()/(energy.mean()+1e-12))]
   feature_seconds=time.perf_counter()-t;actions={}
   for spatial in ['raw_energy1','gss_energy2','gss_all4']:
    if spatial=='raw_energy1':y=clip[:,chs[0]];cost=0.
    else:
     xx=x[:,chs[:2]] if spatial=='gss_energy2' else x
     y,cost=gss_extract(xx,b['diar'],d['speaker'],a,z)
    for beam in [1,5]:
     if spatial=='gss_all4' and beam==5:
      # Identical baseline output; keep is available for zero additional cost.
      rec=json.loads(json.dumps(d['asr']));rec['words']=[dict(w,start=w['start']-a,end=w['end']-a) for w in rec['words']]
      reused=True
     else:rec=model.transcribe(y,beam=beam);reused=False
     for w in rec['words']:w.update(start=w['start']+a,end=w['end']+a,speaker=d['speaker'])
     actions[f'{spatial}_beam{beam}']=dict(spatial=spatial,beam=beam,spatial_seconds=cost,asr=rec,cost_seconds=cost+rec['seconds'],reused_baseline=reused)
   p.write_text(json.dumps(dict(id=ident,scene=s['id'],meeting=s['meeting'],segment_index=i,start=a,end=z,speaker=d['speaker'],features=feat,feature_seconds=feature_seconds,selected_channels=chs,actions=actions,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,oracle=False),indent=2))
   if i%20==0:print('ACTIONS',s['id'],i,len(b['segments']),flush=True)
if __name__=='__main__':main()
