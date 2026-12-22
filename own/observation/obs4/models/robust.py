"""Worst-case treatment utility over two training environments."""
import torch, numpy as np
from torch import nn
class Experts(nn.Module):
 def __init__(self):
  super().__init__()
  self.register_buffer('mu',torch.zeros(2,84))
  self.register_buffer('sd',torch.ones(2,84))
  self.nets=nn.ModuleList([nn.Sequential(nn.Linear(84,48),nn.SiLU(),nn.Dropout(.12),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,20)) for _ in range(2)])
 def forward(self,x):
  z=((x[:,None]-self.mu)/self.sd).clamp(-5,5)
  return torch.stack([m(z[:,j]) for j,m in enumerate(self.nets)],1).reshape(len(x),2,4,5)
 @torch.no_grad()
 def utilities(self,x):
  rates=self(torch.as_tensor(x)).sigmoid()
  rec,harm,false,excess,_=rates.unbind(-1)
  return (rec-.25*harm-.12*false-excess).numpy()
def pick(u,threshold,robust=True):
 value=u.min(1) if robust else u.mean(1)
 return np.where(value.max(1)>threshold,value.argmax(1),-1)
