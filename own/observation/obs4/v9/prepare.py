"""Streaming cache builder for N01, AISHELL and new NOTSOFAR meetings."""
import time,sys
from v9.cache import *
from inference.arrays import records,stream
def cohort(job):
 if job in ('n01','aishell'):return records('test' if job=='aishell' else job)
 return rows(job)
def name(job,r):
 return ('' if job=='shift' else job+'_')+r['id']
def create(job,r):
 target=base/'cache'/(name(job,r)+'.npz')
 if target.exists():return True
 if job in ('n01','aishell'):
  path=RAW/('nemo_N01_0.32.npz' if job=='n01' else 'ac_'+r['id']+'.npz')
  with np.load(path) as a,np.load(RAW/('array_'+r['id']+'.npz')) as pc:
   p=a['p'].reshape(-1,8)
   p=np.pad(p,[(0,-len(p)%24),(0,0)]).reshape(-1,24,8)
   def avg(k):
    z=a[k].astype('f')
    if len(z)==len(p):return z
    return np.pad(z,[(0,-len(z)%24),(0,0)]).reshape(len(p),24,-1).mean(1)
   vals=[p,avg('h'),avg('activity'),pc['mean'][:,3].astype('f'),pc['az'].astype('f')]
   state=History();items=[];n=0
   for x in stream(r,64):
    items.append(block(state,x,*[v[n:n+len(x)] for v in vals]))
    n+=len(x)
   assert n==len(p)
   d=pack(items)
 else:
  inputs=real(r,job)
  if inputs is None:return False
  d=encode(inputs)
 save(target,d)
 print(target,len(d['p']),flush=True)
 return True
if __name__=='__main__':
 for job in sys.argv[1:]:
  todo=cohort(job)
  while todo:
   todo=[r for r in todo if not create(job,r)]
   if todo:time.sleep(6)
