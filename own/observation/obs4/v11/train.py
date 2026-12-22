"""Four matched interventions with a shared risk model and disagreement-conditioned ranking."""
from pathlib import Path
import time,json
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
import v9.model as model
root=Path('v11')
class Choice(nn.Module):
 def __init__(self):
  super().__init__()
  self.register_buffer('mu',torch.zeros(100));self.register_buffer('sd',torch.ones(100))
  self.net=nn.Sequential(nn.Linear(100,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,10))
 def forward(self,x):
  y=self.net(((x-self.mu)/self.sd).clamp(-5,5)).reshape(len(x),4,5)
  return y[:,:,:4].sigmoid(),y[:,:,4]
 @torch.no_grad()
 def choose(self,s):
  r,rank=self(torch.tensor(s,dtype=torch.float32))
  r=r.numpy();rank=rank.numpy()
  der=r[:,:,0]-r[:,:,3]-.25*r[:,:,1]-.12*r[:,:,2]
  net=r[:,:,0]-r[:,:,2]
  safe=np.minimum(der,net)
  best=rank.argmax(1)
  return best,safe[np.arange(len(s)),best]>0,r,rank,der
def experts(d,models):
 from v9.fit import actions
 return np.stack([actions(d,m,s['threshold']) for m,s in models],axis=2).reshape(len(d['p']),4,4)
def study():
 import v9.fit as f
 torch.set_num_threads(2)
 tr=f.pack(f.dataset('train','grow'));dev=f.dataset('dev',None)
 start=time.time()
 old=model.base
 fixed=[model.load('raw13'),model.load('all13')]
 valid=[experts(d,fixed) for d in dev]
 labels=np.zeros((len(tr['p']),4,4),'f')
 for j in [0,1]:
  ix=tr['fold']==j
  proj=model.load('fold'+str(j))
  f.base=model.base=root
  tag='rawfold'+str(j)
  if not (root/'logs'/f'{tag}.json').exists():
   f.fit(f.subset(tr,~ix),dev,tag,13,'raw')
  raw=model.load(tag)
  model.base=f.base=old
  labels[ix]=experts(f.subset(tr,ix),[raw,proj])
 np.savez(root/'logs/teacher.npz',labels=labels,fold=tr['fold'])
 # Robust utility includes the risk of a wrong ID even when the count is correct.
 def target(p):return np.minimum(f.value(p),p[:,:,0]-p[:,:,2])
 devtarget=[target(p) for p in valid]
 ctrl=np.argmin(-np.stack([p.mean(0) for p in devtarget]).min(0))
 (root/'configs/fixed.json').write_text(json.dumps(dict(arm=int(ctrl),means=[t.mean(0).tolist() for t in devtarget]),indent=2))
 y=torch.tensor(labels);truth=torch.tensor(target(labels))
 x=torch.tensor(tr['scout']);pairs=torch.triu_indices(4,4,1);l,r=pairs
 diff=truth[:,l]-truth[:,r]
 print('teacher',len(y),'actionable',int((diff.abs().max(1).values>1e-7).sum()),'fixed',ctrl,flush=True)
 for seed in [13,42,73]:
  torch.manual_seed(seed);net=Choice()
  net.mu.copy_(x.mean((0,1)));net.sd.copy_(x.std((0,1)).clamp(min=.005))
  opt=torch.optim.AdamW(net.parameters(),lr=.002)
  best=-np.inf;hist=[]
  for epoch in range(24):
   for i in torch.randperm(len(x)).split(512):
    rates,rank=net(x[i]);delta=diff[i]
    cost=F.binary_cross_entropy(rates,y[i])
    contrast=(F.softplus(-torch.sign(delta)*(rank[:,l]-rank[:,r]))*delta.abs()).mean()
    loss=cost+8*contrast
    opt.zero_grad();loss.backward();gn=nn.utils.clip_grad_norm_(net.parameters(),3,error_if_nonfinite=True);opt.step()
   scores=[];counts=[]
   for d,u in zip(dev,devtarget):
    a,g,*_=net.choose(d['scout'])
    scores.append(float((u[np.arange(len(a)),a]*g).mean()))
    counts.append(int(g.sum()))
   val=min(scores)
   row=dict(epoch=epoch,bce=float(cost),ranking=float(contrast),grad=float(gn),score=val,dev=scores,chosen=counts)
   hist.append(row)
   if val>best:
    best=val;torch.save(dict(state=net.state_dict(),seed=seed,selection=row),root/'ckpt'/f'policy{seed}.pt')
  (root/'logs'/f'policy{seed}.json').write_text(json.dumps(hist,indent=2))
  print(seed,max(hist,key=lambda r:r['score']),time.time()-start,flush=True)
if __name__=='__main__':study()
