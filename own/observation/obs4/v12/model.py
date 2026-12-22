"""Block-local decisions. Memory stores only unlabelled coarse measurements."""
from pathlib import Path
import numpy as np, torch
from torch import nn
root=Path('v12')
Q=np.arange(3)
def proposal(p,c):
    # One challenger per 80 ms, committed only on frames with one active slot.
    v=p.reshape(-1,3,8,8)
    active=v>=.5
    valid=(active.sum(-1)==1)
    mix=np.where(valid[...,None]&~active,v,-1)
    slot=mix.max(2).argmax(2)
    i=np.arange(len(p))[:,None]
    x=c[i,Q,slot]
    values=np.take_along_axis(v,slot[:,:,None,None],axis=3)[...,0]
    keep=(values<.5)&valid
    return slot,x,values,keep

class Reference:
    """Shadow state for both microphone groups, indexed by predicted dominant."""
    def __init__(self):
        self.mean=np.zeros((8,2,16),'f')
        self.var=np.zeros_like(self.mean)
        self.n=np.zeros(8,'f')
    def before(self,p,scout):
        m=p.mean(1);top=m.argmax(1);s=np.sort(m,1)
        # Energy, coherence, and coarse dominant profile. Never a chosen fine feature.
        z=scout[:,:,60:76]
        state=np.zeros_like(z)
        for i,a in enumerate(top):
            n=self.n[a]
            state[i]=(z[i]-self.mean[a])/np.sqrt(self.var[a]+.0025)*min(n/8,1)
            if s[i,-1]>.85 and s[i,-2]<.05:
                rate=max(.035,1/(1+n))
                diff=z[i]-self.mean[a]
                self.mean[a]+=rate*diff
                self.var[a]=(1-rate)*(self.var[a]+rate*diff**2)
                self.n[a]=min(512,n+1)
        return state.clip(-6,6)

def preview(state,p,c,s):
    slot,x,values,valid=proposal(p,c)
    z=state.before(p,s)
    # Rank-indexed speaker pattern from the 3 highest posterior slots.
    rank=np.argsort(np.argsort(-p.mean(1),1),1)
    rank=np.take_along_axis(rank,slot,1)
    templ=s[:,:,64:].reshape(len(p),2,3,12)
    co=templ[np.arange(len(s))[:,None,None],np.arange(2)[None,:,None],np.minimum(rank[:,None],2)]
    co*=rank[:,None,:,None]<3
    def extend(v):return np.broadcast_to(v,(len(p),2,3,v.shape[-1]))
    pre=np.concatenate((extend(x[:,None]),extend(s[:,:,None,60:76]),co,extend(z[:,:,None])),3)
    logit=np.log(np.maximum(values,1e-6)/np.maximum(1-values,1e-6))
    return slot,valid,logit,pre
def detail(spatial,slot):
    # Per-challenger margin over the other slot templates at the same time.
    n=len(slot)
    x=spatial[np.arange(n)[:,None],Q,slot]
    mask=np.arange(8)!=slot[:,:,None]
    margin=x[..., [0,7,10]]-np.where(mask[...,None],spatial[..., [0,7,10]],-np.inf).max(2)
    return np.concatenate([x,margin],-1)
def make(d):
    slot,valid,logit,pre=preview(Reference(),d['p'],d['common'],d['scout'])
    z=np.stack([detail(d['space'][:,j],slot) for j in range(2)],1)
    return dict(slot=slot,valid=valid,logit=logit,x=np.concatenate([pre,z],-1))

class Risk(nn.Module):
    """Two receptive fields, same predictor. First logit is correct recovery,
    second is an extra counted speaker. Wrong ID is the complement of correct."""
    def __init__(self,variant='full'):
        super().__init__()
        self.register_buffer('mean',torch.zeros(79))
        self.register_buffer('scale',torch.ones(79))
        mask=torch.ones(79)
        if variant=='acoustic':mask[14]=0;mask[18:]=0
        if variant=='no_reference':mask[48:64]=0
        if variant=='no_phase':mask[14]=0;mask[18:20]=0
        if variant=='no_projection':
            mask[29:36]=0;mask[41:48]=0;mask[57:64]=0;mask[69:76]=0;mask[77:]=0
        if variant=='no_history':mask[9:15]=0;mask[24:]=0
        self.register_buffer('mask',mask)
        self.net=nn.Sequential(nn.Linear(80,48),nn.SiLU(),nn.Linear(48,24),nn.SiLU(),nn.Linear(24,4))
    def forward(self,x,logit,coarse=False):
        z=((x-self.mean)/self.scale).clamp(-6,6)*self.mask
        if coarse:z=torch.cat([z[...,:64],torch.zeros_like(z[...,64:])],-1)
        level=torch.full_like(z[...,0:1],float(coarse))
        u=self.net(torch.cat((z,level),-1))
        scale=.03+1.50*u[...,2:].sigmoid()
        return u[...,None,:2]+scale[...,None,:]*logit[...,None]*x.new_tensor([1,-1])

@torch.no_grad()
def rate(model,x,logit,coarse=False):
    x=torch.as_tensor(x,dtype=torch.float32)
    if x.shape[-1]==64:x=nn.functional.pad(x,(0,15))
    return model(x,torch.as_tensor(logit,dtype=torch.float32),coarse).sigmoid().numpy()
def value(r):
    return r[...,0]-.35*(1-r[...,0])-.65*r[...,1]
def route(model,pre,logit,valid,t):
    r=rate(model,pre,logit[:,None],True)
    utility=value(r)
    score=(np.maximum(utility-t,0)*valid[:,None]).sum((2,3))
    return score.argmax(1),score
def emit(p,slot,valid,score,t):
    add=valid&(score>=t)
    b=p.reshape(-1,3,8,8)>=.5
    return (b|(add[...,None]&(np.arange(8)==slot[:,:,None,None]))).reshape(-1,24,8)
def load(tag='full13'):
    ck=torch.load(root/'ckpt'/(tag+'.pt'),map_location='cpu',weights_only=False)
    m=Risk();m.load_state_dict(ck['state'])
    return m.eval(),ck['selection']
