"""Isolate the marginal benefit of microphone group A vs B.
Anti-symmetry under group swap is structural. No gating decisions are learned here."""
import torch
from torch import nn
import numpy as np
class Contrast(nn.Module):
 def __init__(self):
  super().__init__()
  self.register_buffer('mu',torch.zeros(75))
  self.register_buffer('sd',torch.ones(75))
  self.branch=nn.Sequential(nn.Linear(75,32),nn.Tanh(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,2))
 def pairs(self,x):
  return torch.stack([torch.cat([x[:,9*j:9*(j+1)],x[:,18:]],1) for j in (0,1)],1)
 def forward(self,x):
  v=self.branch(((self.pairs(x)-self.mu)/self.sd).clamp(-5,5))
  return v[:,0]-v[:,1]
 def choose(self,x,initial):
  with torch.no_grad():
   delta=self(torch.as_tensor(x)).numpy()
  a=np.maximum(0,initial)
  mode=a%2
  return np.where(initial<0,-1,mode+2*(delta[np.arange(len(a)),mode]<0)),delta
