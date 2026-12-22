"""One selected head per commitment. The safe gate acts on output, not invocation count."""
import json,time,sys
import torch,numpy as np
from pathlib import Path
from v9.live import Stream,rounded
from v11.decide import One
from v9.features import groups
from models.nemo import Nemotron
from models.phase import PhaseCoder
from inference.arrays import UMA
import hardware.paced as bench
class Adaptive(Stream):
 def reset(self):
  super().reset()
  self.agent=One()
 @torch.inference_mode()
 def push(self,x):
  if x.shape!=(160,len(self.xyz)):raise ValueError('expected 160 samples per microphone')
  self.ring[:-160]=self.ring[160:];self.ring[-160:]=x
  self.i+=1;start=self.i-33
  if start<0 or start%24:return
  t=time.perf_counter()
  self.s,d=self.nemo.step(self.s,self.ring[None,0 if start else 320:,0].copy(),2 if start else 0)
  p=d['p'];h,act=[rounded(d[k].mean(1)) for k in ('h','activity')]
  t1=time.perf_counter()
  ids=groups(len(self.xyz),4)[0]
  z=self.phase(self.ring[160:4160][:,ids][None].copy(),self.xyz[ids])
  mid=rounded(z['mean'][:,3].cpu().numpy());az=rounded(z['az'].cpu().numpy())
  t2=time.perf_counter()
  data=self.agent.run(self.ring[None,320:4160],p,h,act,mid,az)
  q=data.pop('q');active=data.pop('activity')
  prob=np.where(active & (p<.5),q,p)[0]
  solo=sum(prob[:,j]*np.prod(1-np.delete(prob,j,axis=1),1) for j in range(8))
  azbin=int(az.argmax())
  return dict(frame=np.arange(start,start+24),input_through=self.i,slot=np.arange(8),activity=active[0],
     p=prob,base=p[0],recovery=q[0],az=az[0],azimuth_deg=(10*azbin-180) if azbin<37 else np.nan,
     overlap_independence=(1-np.prod(1-prob,axis=1)-solo).clip(0,1),cache=self.s.spkcache.size(1),fifo=self.s.fifo.size(1),
     stages_ms=np.diff([t,t1,t2,time.perf_counter()])*1000,**data)
if __name__=='__main__':
 from v9.live import check
 from inference.arrays import array
 torch.set_num_threads(2);assert not torch.cuda.is_available()
 n=Nemotron();p=PhaseCoder();bench.RAW=Path('v11/results')
 for v in sys.argv[1:]:
  engine=Adaptive if v=='v11' else Stream
  version='v9' if v=='v11' else v
  res=check(engine(n,p,array(8),version))
  e=engine(n,p,UMA,version)
  for _ in range(33):e.push(np.zeros((160,16),'f'))
  report=bench.paced(e,steps=120,label=v)
  report.update(test=res,version=v)
  (bench.RAW/('paced_'+v+'.json')).write_text(json.dumps(report,indent=2));print(report,flush=True)
