"""Bounded PCM to V9-compatible spatial observations, no labels."""
import sys,time,json
from v12.acquire import base,paths,atomic
from v9.features import History,block,groups
from v9.cache import pack,save
from inference.arrays import stream,array
from models.phase import PhaseCoder
import torch,numpy as np

def records(job):
 if job=='css':return [dict(id=i,paths=[str(p)]) for i,p in paths(job)]
 return json.load(open(base/job/f'{job}.json'))

def chunks(r):
 if 'samples' in r:
  from inference.physical import pcm
  yield from pcm(r)
 else:yield from stream(r,48)

def run(job,mode):
 t=time.time()
 torch.set_num_threads(2)
 if mode=='pc':pc=PhaseCoder()
 for r in records(job):
  root=base/'cache'/r['id']
  name=lambda k:root.with_name(r['id']+k+'.npz')
  dest=name('_pc' if mode=='pc' else '')
  if dest.exists():continue
  if mode=='features':
   with np.load(name('_pc')) as z,np.load(name('_ac')) as a:
    vals=[a['p'].reshape(-1,24,8),a['h'].astype('f'),a['activity'].astype('f'),z['mid'].astype('f'),z['az'].astype('f')]
   assert all(len(v)==len(vals[0]) for v in vals)
  out=[];state=History();prev=None;n=0
  for x in chunks(r):
   if mode=='pc':
    m=x.shape[-1];ids=groups(m,4)[0]
    if prev is None:prev=np.zeros((160,4),'f')
    pcm=np.vstack((prev,x[:,:,ids].reshape(-1,4)));prev=pcm[-160:].copy()
    w=np.lib.stride_tricks.sliding_window_view(pcm,4000,axis=0)[::3840].swapaxes(1,2)
    z=pc(w.copy(),array(m)[ids])
    out.append(dict(mid=z['mean'][:,3].numpy().astype('f2'),az=z['az'].numpy().astype('f2')))
   else:out.append(block(state,x,*[v[n:n+len(x)] for v in vals]))
   n+=len(x)
  if mode=='features':
   assert n==len(vals[0]);save(dest,pack(out))
  else:atomic(dest,**pack(out))
  print(dest,n,round(time.time()-t,2),flush=True)
if __name__=='__main__':run(*sys.argv[1:])
