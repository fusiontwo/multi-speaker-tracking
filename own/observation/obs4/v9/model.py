"""Per-slot posterior correction and paired microphone effect prediction."""
import numpy as np, torch
from torch import nn
from v9.freeze import base
class Head(nn.Module):
 def __init__(self,variant='all'):
  super().__init__()
  mask=torch.ones(32)
  if variant=='acoustic':mask[14]=0;mask[18:]=0
  if variant=='no_phase':mask[14]=0;mask[18:20]=0
  if variant=='raw':mask[25:]=0
  if variant=='no_memory':mask[9:15]=0;mask[20:]=0;mask[22]=1
  if variant=='no_hidden':mask[13]=0;mask[15:18]=0
  if variant=='memory':mask[20:]=0
  if variant=='posterior':mask[13:]=0
  self.register_buffer('mask',mask)
  self.register_buffer('mu',torch.zeros(32));self.register_buffer('sd',torch.ones(32))
  self.net=nn.Sequential(nn.Linear(32,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))
 def forward(self,features,logit):
  y=self.net(((features-self.mu)/self.sd).clamp(-5,5)*self.mask)
  return y[...,0,None]+(.1+1.3*torch.sigmoid(y[...,1,None]))*logit
def patches(p):
 return p.reshape(len(p),3,8,8).transpose(0,1,3,2).copy()
def prior(p):
 return torch.logit(torch.tensor(patches(p)),eps=1.e-5)
@torch.no_grad()
def predict(model,c,space,p):
 x=torch.tensor(np.concatenate((c,space),-1),dtype=torch.float32)
 y=model(x,prior(p)).sigmoid().numpy()
 return y.transpose(0,1,3,2).reshape(-1,24,8)
def emit(p,q,threshold):
 h=p>=.5
 score=np.where(h,-1,q)
 offer=(score.max(2)>=threshold)&(h.sum(2)==1)
 return h|(offer[:,:,None]&(np.arange(8)==score.argmax(2)[:,:,None]))
class Router(nn.Module):
 """The same function is applied to each group, with a sign-changing treatment contrast."""
 def __init__(self):
  super().__init__()
  self.register_buffer('mu',torch.zeros(100));self.register_buffer('sd',torch.ones(100))
  self.f=nn.Sequential(nn.Linear(100,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,5))
 def forward(self,x):
  y=self.f(((x-self.mu)/self.sd).clamp(-5,5))
  rates=y[...,:4].sigmoid()
  diff=y[:,:,4]-y[:,:,4].mean(1,keepdim=True)
  return rates,diff
 @torch.no_grad()
 def choose(self,s,mode='contrast'):
  rates,diff=self(torch.as_tensor(s,dtype=torch.float32))
  rec,harm,fp,extra=rates.unbind(-1)
  gain=rec-.25*harm-.12*fp-extra
  value=gain.mean(1,keepdim=True)+diff if mode=='contrast' else gain
  return value.argmax(1).numpy(),value.numpy(),rates.numpy()
def load(tag):
 d=torch.load(base/'ckpt'/f'{tag}.pt',map_location='cpu',weights_only=False)
 model=Router() if tag.startswith('route') else Head()
 model.load_state_dict(d['state'])
 return model.eval(),d['selection']
