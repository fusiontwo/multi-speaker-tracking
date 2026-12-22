"""Single-action PCM inference. The producer supplies one 10 ms packet per call."""
import sys,json,time
from pathlib import Path
import torch,numpy as np
from v9.features import block,History,groups
from v9.model import predict,emit
import v9.model as model
def rounded(x):return x.astype('f2').astype('f')
class Stream:
 def __init__(self,nemo,phase,xyz,version='v9',mode='route'):
  self.nemo=nemo;self.phase=phase;self.xyz=xyz;self.mode=mode
  model.base=Path(version)
  self.router,_=model.load('route13')
  self.head,selection=model.load('all13')
  self.t=selection['threshold'];self.reset()
 def reset(self):
  self.s=self.nemo.init(1);self.hist=History()
  self.ring=np.zeros((5600,len(self.xyz)),'f')
  self.i=0
 @torch.inference_mode()
 def push(self,x):
  if x.shape!=(160,len(self.xyz)):raise ValueError('expected 160 samples per microphone')
  self.ring[:-160]=self.ring[160:];self.ring[-160:]=x
  self.i+=1;start=self.i-33
  if start<0 or start%24:return
  t=time.perf_counter()
  self.s,d=self.nemo.step(self.s,self.ring[None,0 if start else 320:,0].copy(),2 if start else 0)
  p=d['p']
  h,act=[rounded(d[k].mean(1)) for k in ('h','activity')]
  t1=time.perf_counter()
  ids=groups(len(self.xyz),4)[0]
  z=self.phase(self.ring[160:4160][:,ids][None].copy(),self.xyz[ids])
  mid=rounded(z['mean'][:,3].cpu().numpy());az=rounded(z['az'].cpu().numpy())
  t2=time.perf_counter()
  trace={}
  def choose(s):
   a,u,r=self.router.choose(rounded(s))
   trace.update(utility=u[0],rates=r[0])
   return a if self.mode=='route' else np.ones_like(a)
  c,features,a=block(self.hist,self.ring[None,320:4160],p,h,act,mid,az,choose)
  q=predict(self.head,rounded(c),rounded(features),p)
  active=emit(p,q,self.t)
  prob=np.where(active & (p<.5),q,p)[0]
  solo=sum(prob[:,j]*np.prod(1-np.delete(prob,j,axis=1),1) for j in range(8))
  azbin=int(az.argmax())
  return dict(frame=np.arange(start,start+24),input_through=self.i,slot=np.arange(8),activity=active[0],
     p=prob,base=p[0],recovery=q[0],action=a[0],spatial=features[0],az=az[0],azimuth_deg=(10*azbin-180) if azbin<37 else np.nan,
     overlap_independence=(1-np.prod(1-prob,axis=1)-solo).clip(0,1),cache=self.s.spkcache.size(1),fifo=self.s.fifo.size(1),
     stages_ms=np.diff([t,t1,t2,time.perf_counter()])*1000,**trace)
def check(e):
 from data.scenes import RAW
 with np.load(RAW/'audio_dev_0000.npz') as d:pcm=d['x'][0].reshape(-1,160,8)
 def run(x):
  e.reset();out=[]
  for i,xx in enumerate(x):
   r=e.push(xx)
   if r is None:continue
   assert r['input_through']==i+1==r['frame'][0]+33
   assert r['frame'][0]==24*len(out)
   assert max(r['cache'],r['fifo'])<=264
   assert not ((r['base']>=.5)&~r['activity']).any()
   out.append(r)
  return out
 cut=153
 alt=pcm[:cut+24].copy();alt[cut:]*=-5
 a,b,c=run(pcm[:cut+24]),run(alt),run(pcm[:cut])
 assert len(c)==6 and len(a)==len(b)==7
 for i in range(6):
  for key in set(c[i])-{'stages_ms'}:
   np.testing.assert_array_equal(a[i][key],b[i][key]);np.testing.assert_array_equal(a[i][key],c[i][key])
 assert np.any(a[-1]['base']!=b[-1]['base'])
 return dict(unchanged_frames=144,altered=True,truncated=True,reset=True,ring=e.ring.nbytes,history=sum(v.nbytes for v in vars(e.hist).values()))
if __name__=='__main__':
 from models.nemo import Nemotron
 from models.phase import PhaseCoder
 from inference.arrays import UMA,array
 import hardware.paced as bench
 version=sys.argv[1]
 torch.set_num_threads(2);assert not torch.cuda.is_available()
 n=Nemotron();ph=PhaseCoder()
 bench.RAW=Path(version)/'results'
 result=check(Stream(n,ph,array(8),version))
 print(result)
 for mode in sys.argv[2:]:
  e=Stream(n,ph,UMA,version,mode)
  for _ in range(33):e.push(np.zeros((160,16),'f'))
  r=bench.paced(e,steps=120)
  r.update(ring_bytes=e.ring.nbytes,state_bytes=sum(v.nbytes for v in vars(e.hist).values()),head_params=sum(p.numel() for p in e.head.parameters()),router_params=sum(p.numel() for p in e.router.parameters()),tests=result)
  (bench.RAW/('paced_'+mode+'.json')).write_text(json.dumps(r,indent=2));print(r,flush=True)
