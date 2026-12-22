"""Bounded memory. No reference or candidate outcome is used for inference."""
import numpy as np
from scipy.special import softmax
from scipy.fft import rfft
from models.spatial import groups,F
I,J=np.triu_indices(4,1)
WIN=np.hanning(256).astype('f')
def fft(x):
 # [B,3,w,256,M]
 return rfft(x*WIN[None,None,None,:,None],axis=3)[:,:,:,F]
def ipd(z):
 z=z/np.maximum(abs(z),1e-7)
 return (z[...,I]*z[...,J].conj()).mean(2)
def preview(x):
 b=len(x);m=x.shape[-1]
 w=x.reshape(b,3,5,256,m)
 z=fft(w[:,:,2:3])
 sets=groups(m,4)[:2]
 moments=np.stack([ipd(z[...,ids]) for ids in sets],1)
 stats=[]
 for ids in sets:
  s=z[...,ids];p=ipd(s)
  stats.append(np.stack([np.log10((abs(s)**2).mean((1,2,3,4))+1e-9),abs(p.mean(1)).mean((1,2)),p.real.mean((1,2,3)),abs(p.imag).mean((1,2,3))],1))
 return z,moments,np.stack(stats,1)
def detailed(x,z,group):
 ids=groups(x.shape[-1],4)[group]
 w=x[:,:,ids].reshape(len(x),3,5,256,4)
 other=fft(w[:,:,[0,1,3,4]])
 return ipd(np.concatenate((other,z[...,ids]),2))
def unit(x):
 return x/np.maximum(1.e-7,np.linalg.norm(x,axis=-1,keepdims=True))
def spatial(current,memory,top):
 # Cross-channel pattern after subtracting the enrolled primary. Matched direction
 # is the difference of two speaker patterns, with shrinkage towards no effect.
 t=memory
 a=memory[np.arange(len(t)),top][:,None,None]
 x=current[:,:,None]
 t=t[:,None]
 def dot(p,q):return (p.real*q.real+p.imag*q.imag).mean(-1)
 corr=dot(x,t)
 self_norm=dot(t,t)
 energy=dot(x,x)
 # Anchor nuisance scale is unknown. Residualize both query and observation
 # against the enrolled dominant pattern in the real IPD inner product.
 den=np.maximum(dot(a,a),1e-6)
 residual=x-a*(dot(x,a)/den)[...,None]
 direction=t-a*(dot(t,a)/den)[...,None]
 sep=dot(direction,direction)
 strength=np.where((self_norm>1e-6)&(energy>1e-6),dot(residual,direction)/(.08+sep),0.)
 projected=np.maximum(strength,0)**2*sep
 err=dot(residual,residual)
 def spread(v):return np.broadcast_to(v,corr.shape)
 avg=lambda v:spread(v).mean(-1)
 return np.stack([avg(corr),corr.std(-1),avg(energy),avg(self_norm),avg(dot(x,a)),avg(err),avg(sep),avg(strength),strength.std(-1),avg(projected),avg(projected/(.04+err)),avg((strength>.35).astype('f'))],-1).astype('f')
class History:
 def __init__(self):
  self.m=np.zeros((2,8,len(F),6),'complex64')
  self.voice=np.zeros((8,192),'f'); self.pc=np.zeros((8,256),'f')
  self.count=np.zeros(8,'f');self.age=np.full(8,500,'f');self.prev=np.zeros(8,'f');self.avg=np.zeros(8,'f')
 def update(self,p,h,mid,mom):
  top=p.mean(0).argmax()
  order=np.sort(p.mean(0))
  self.age=np.minimum(self.age+1,500)
  self.prev=p[-1].copy();self.avg=.8*self.avg+.2*p.mean(0)
  if order[-1]>.80 and order[-2]<.08:
   a=max(.12,1/(1+self.count[top]))
   self.m[:,top]=(1-a)*self.m[:,top]+a*mom.mean(1)
   self.voice[top]=unit((1-a)*self.voice[top]+a*h)
   self.pc[top]=unit((1-a)*self.pc[top]+a*mid)
   self.count[top]=min(self.count[top]+1,500);self.age[top]=0
 def common(self,p,h,act,mid,az,mom,stats):
  b=len(p);av=p.mean(1);top=av.argmax(-1)
  h=unit(h);mid=unit(mid)
  mem=np.empty((b,*self.m.shape),'complex64')
  history=np.empty((b,8,6),'f')
  for i in range(b):
   mem[i]=self.m
   history[i]=np.stack([self.prev,self.avg,np.minimum(1,self.count/5),1/(1+self.age),self.voice@h[i],self.pc@mid[i]],1)
   self.update(p[i],h[i],mid[i],mom[i])
  sub=p.reshape(b,3,8,8)
  avg=sub.mean(2)
  m=avg.max(2,keepdims=True)
  vv=np.stack([np.broadcast_to(q,avg.shape) for q in [avg,sub.max(2),sub.min(2),sub[:,:,-1]-sub[:,:,0],m,avg.sum(2,keepdims=True)-m,av[:,None],np.log(avg+1.e-6),np.broadcast_to(np.arange(8),(b,1,8))/8]],-1)
  history=np.broadcast_to(history[:,None],(*avg.shape,6))
  def glob(g):return np.broadcast_to(g[:,None,None,:],(*avg.shape,g.shape[-1]))
  common=np.concatenate([vv,history,glob(softmax(act,axis=-1)),glob(np.stack([az[:,:37].max(1),az[:,37]],1))],-1).astype('f')
  cheap=np.stack([spatial(mom[:,j,:,:, :][:,:,::4],mem[:,j,:,::4],top) for j in range(2)],1)
  ids=np.argsort(-av,1)[:,:3]
  ix=np.arange(b)[:,None]
  ctx=common.mean(1)[ix,ids].reshape(b,-1)
  sel=np.stack([cheap[:,j].mean(1)[ix,ids].reshape(b,-1) for j in range(2)],1)
  scout=np.concatenate([np.broadcast_to(ctx[:,None],(b,2,ctx.shape[-1])),stats,sel],2).astype('f')
  return common,mem,top,scout
def block(state,x,p,h,act,mid,az,choose=None):
 z,mom,stats=preview(x)
 c,mem,top,s=state.common(p,h,act,mid,az,mom,stats)
 if choose is None:
  both=np.stack([spatial(detailed(x,z,j),mem[:,j],top) for j in (0,1)],1)
  return dict(common=c,space=both,scout=s,p=p)
 a=choose(s)
 selected=np.zeros((*c.shape[:-1],12),'f')
 for j in (0,1):
  rows=np.flatnonzero(a==j)
  if len(rows):selected[rows]=spatial(detailed(x[rows],z[rows],j),mem[rows,j],top[rows])
 return c,selected,a
