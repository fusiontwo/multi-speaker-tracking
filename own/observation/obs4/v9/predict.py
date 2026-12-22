"""Blind replay and paired diagnostics. Online single-action path is in live.py."""
from pathlib import Path
from functools import lru_cache
import sys,json
from v9.prepare import cohort,name,base,real,atomic,np
import torch
import v9.model as model
from v9.attention import Attention,select
from v9.model import emit,predict
@lru_cache(None)
def load(tag):
 return model.load(tag)
def legacy(r,job):
 from models.policy import State,chosen,load_policy,decide,spatial,load_head,posterior,corrected
 from models.scout import scout
 from models.recovery import encode,Memory
 from models.spatial import observe
 from inference.arrays import array
 x,p,h,act,mid,az=real(r,job);xyz=array(7)
 c=State().common(p,h,act,az,mid,scout(x))
 policy,floor=load_policy('m5_13')
 a=decide(policy,c['obs'],floor=floor)[0]
 out={'m5':chosen(x,xyz,c,a)[0]}
 g,s,_=encode(p,h,act,mid,az,observe(x,xyz).astype('f2'),spatial(False),Memory())
 for v in ['late','concat','attention','full','efficient']:
  head,t=load_head(v+'_13');out[v]=corrected(p,posterior(head,g,s,p),t)
 return out
def replay(d,attn,seed):
 p=d['p'];c=d['common'];sp=d['space'];s=d['scout'];k=np.arange(len(p))
 o={'nemotron':p>=.5,'tuned':p>=.36,'conditional':emit(p,p,.38)}
 m,sel=load('all13');t=sel['threshold']
 def infer(m,t,x):return emit(p,predict(m,c,x,p),t)
 rt=load('route13')[0]
 a,u,r=rt.choose(s)
 action=dict(route=a,gain=rt.choose(s,'gain')[0],energy=s[:,:,60].argmax(1),coherence=s[:,:,61].argmax(1),
             rand=np.random.default_rng(seed).integers(0,2,len(p)),attn=select(attn,d))
 # Diagnostic cache obtains both actions only for offline paired evaluation.
 for j,key in enumerate(['A','B']):o[key]=infer(m,t,sp[:,j])
 for v,i in action.items():o[v]=np.where(i[:,None,None]==1,o['B'],o['A'])
 q=predict(m,c,sp[k,a],p)
 assert np.array_equal(o['route'],emit(p,q,t))
 for v in ['acoustic','raw','no_memory','no_phase','no_hidden','memory','posterior']:
  if not (model.base/'ckpt'/(v+'13.pt')).exists():continue
  h,sel=load(v+'13')
  o[v]=infer(h,sel['threshold'],sp[:,1])
 for run in [42,73]:
  h,sel=load('all'+str(run));act=load('route'+str(run))[0].choose(s)[0]
  o['route'+str(run)]=infer(h,sel['threshold'],sp[k,act])
  o['B'+str(run)]=infer(h,sel['threshold'],sp[:,1])
 o['shuffle']=infer(m,t,np.roll(sp[:,1],1,axis=2))
 return o,dict(q=q.astype('f2'),rates=r,utility=u,**{'action_'+v:j.astype('u1') for v,j in action.items()})
def main(version,jobs):
 torch.set_num_threads(1);model.base=Path(version)
 attn=Attention()
 attn.load_state_dict(torch.load(base/'ckpt/attn.pt',map_location='cpu',weights_only=False)['state'])
 for job in jobs:
  for i,r in enumerate(cohort(job)):
   f=name(job,r)
   target=model.base/'results'/(f+'.npz')
   if target.exists():continue
   with np.load(base/'cache'/(f+'.npz')) as z:
    assert set(z.files)=={'common','p','space','scout'}
    d={k:z[k].astype('f') for k in z.files}
   o,debug=replay(d,attn,i+5467)
   if version=='v9' and job in ('crop','test'):o.update(legacy(r,job))
   atomic(target,**{'hyp_'+v:np.packbits(h,axis=-1) for v,h in o.items()},**debug)
   if i%10==0:print(target,flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2:])
