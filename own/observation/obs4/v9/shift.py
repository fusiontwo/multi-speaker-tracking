"""Unseen recordings. Speaker 2 optionally changes location between two utterances."""
from data.scenes import manifest,ring,response,np,sf,atomic,oaconvolve
from data.freeze import root
from v9.freeze import base,lock,sha
import json,time
def freeze():
 seen=[r for s in ('train','dev','test','confirm') for r in manifest('synth',s)]
 seen+=list(map(json.loads,open('data/manifests/stress.jsonl')))
 used={v for r in seen for v in r['sha']}
 forbid={v for s in ('train','dev') for r in manifest('synth',s) for v in r['spk']}
 files=sorted((root/'librispeech-spatex-train/LibriSpeech/test-clean').glob('*/*/*.flac'))
 rng=np.random.default_rng(9831);rng.shuffle(files)
 group=[];rows=[]
 for f in files:
  sid=f.parent.parent.name
  if sid in forbid or (group and sid==group[0].parent.parent.name) or sf.info(f).frames<38400:continue
  key=sha(f)
  if key in used:continue
  used.add(key);group.append(f)
  if len(group)==2:
   i=len(rows)
   rows.append(dict(id=f'shift{i:03}',seed=90800+i,spk=[p.parent.parent.name for p in group],paths=list(map(str,group)),sha=list(map(sha,group)),room=f'shift{i:03}',radius=.048,change=bool(i%2),blocks=16))
   group=[]
  if len(rows)==160:break
 assert len(rows)==160
 p=base/'configs/shift.json';lock(p,json.dumps(rows,indent=2));lock(base/'configs/shift.sha256',f'{sha(p)}  {p}\n')
 print(len(rows),len({v for r in rows for v in r['spk']}),flush=True)
 return rows
def scene(r):
 rng=np.random.default_rng(r['seed']);xyz=ring(8,r['radius'])
 room=rng.uniform([4,4,3],[9,7,4]);rt=rng.uniform(.2,.7)
 a,b=rng.uniform(0,360,2);c=(b+rng.choice([45,-45,90,-90]))%360 if r['change'] else b
 gap=rng.uniform(0,30)
 x=[]
 for path in r['paths']:
  v=sf.read(path,dtype='float32')[0]
  start=(len(v)-38400)//2;v=v[start:start+38400]
  x.append(v/max(.0001,v.std()))
 clean=np.zeros((3,61440),'f')
 clean[0,1600:14400]=x[0][:12800];clean[0,32000:57600]=x[0][12800:]
 clean[1,16000:30400]=x[1][:14400]
 n=int(rng.choice([3200,8000,16000,22400]))
 clean[2,34000:34000+n]=x[1][14400:14400+n]*10**(-gap/20)
 h=[response(xyz,room,az,rng,rt) for az in [a,b]]
 h.append(response(xyz,room,c,rng,rt) if r['change'] else h[1])
 im=[oaconvolve(s[:,None],v,axes=0)[:61440] for s,v in zip(clean,h)]
 power=np.stack([(z[:,0].reshape(384,160)**2).mean(1) for z in [im[0],im[1]+im[2]]],1)
 y=np.stack([(s.reshape(384,160)**2).mean(1)>s.var()*1e-3 for s in clean],1)
 mix=sum(im)+rng.normal(0,.01,(61440,8)).astype('f')
 return mix*.85/max(.1,float(abs(mix).max())),np.stack([y[:,0],y[:,1]|y[:,2]],1),power,xyz,np.array([a,b,c,gap,rt,n])
def main():
 import torch
 from models.nemo import Nemotron
 from inference.acoustic import compact
 from models.phase import PhaseCoder
 from models.phase_shards import encode_scene
 from v9.cache import encode
 rows=freeze();torch.set_num_threads(4)
 model=Nemotron();phase=PhaseCoder()
 start=time.time()
 for i in range(0,len(rows),16):
  rs=rows[i:i+16]
  if all((base/'cache'/(r['id']+'.npz')).exists() for r in rs):continue
  x,y,power,xyz,meta=map(np.stack,zip(*(scene(r) for r in rs)))
  ac=compact(model.infer(x[:,:,0].copy()));pc=encode_scene(phase,x,xyz)
  for j,r in enumerate(rs):
   d=encode([x[j].reshape(16,3840,8),ac['p'][j].reshape(-1,24,8),ac['h'][j].astype('f'),ac['activity'][j].astype('f'),pc['mean'][j,:,3].astype('f'),pc['az'][j].astype('f')])
   atomic(base/'cache'/(r['id']+'_ref.npz'),y=y[j],power=power[j],meta=meta[j])
   atomic(base/'cache'/(r['id']+'.npz'),**d)
  print(i+16,round(time.time()-start,2),flush=True)
if __name__=='__main__':main()
