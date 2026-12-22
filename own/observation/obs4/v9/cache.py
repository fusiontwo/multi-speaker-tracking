from v9.pc import rows,wave
from v9.features import History,block
from v9.freeze import base
from data.scenes import RAW,atomic,np
import sys,time
def real(r,job):
 name=r['id']
 if (RAW/f'ac_{name}.npz').exists():
  ac=RAW/f'ac_{name}.npz';pc=RAW/f'array_{name}.npz'
 else:
  ac=base/'cache'/f"{job}_{name}_ac.npz"
  pc=base/'cache'/f"{job}_{name}_pc.npz"
 if not (ac.exists() and pc.exists()):return None
 with np.load(ac) as a,np.load(pc) as z:
  x=wave(r,job);p=a['p'].reshape(-1,24,8)
  assert len(x)==len(p)
  return x,p,a['h'].astype('f'),a['activity'].astype('f'),(z['mid'] if 'mid' in z else z['mean'][:,3]).astype('f'),z['az'].astype('f')
def pack(items):
 return {k:np.concatenate([v[k] for v in items]) for k in items[0]}
def encode(data):
 state=History()
 return pack([block(state,*[v[i:i+80] for v in data]) for i in range(0,len(data[0]),80)])
def synth(split,i):
 s=f'{split}_{i:04}'
 with np.load(RAW/f'audio_{s}.npz') as x,np.load(RAW/f'ac_{s}.npz') as ac,np.load(RAW/f'pc_{s}.npz') as pc:
  return pack([encode(v) for v in zip(x['x'].reshape(16,24,3840,8),ac['p'].reshape(16,24,24,8),ac['h'].astype('f'),ac['activity'].astype('f'),pc['mean'][:,:,3].astype('f'),pc['az'].astype('f'))])
def save(path,d):
 assert all(np.isfinite(v).all() for v in d.values())
 atomic(path,**{k:v if k=='p' else v.astype('f2') for k,v in d.items()})
if __name__=='__main__':
 start=time.time()
 for job in sys.argv[1:]:
  if job=='synth':
   for split,n in [('train',32),('dev',8)]:
    for i in range(n):
     path=base/'cache'/f'syn_{split}_{i:04}.npz'
     if not path.exists():save(path,synth(split,i))
   continue
  for r in rows(job):
   path=base/'cache'/f"{job}_{r['id']}.npz"
   if path.exists():continue
   d=real(r,job)
   if d is None:continue
   save(path,encode(d));print(path,len(d[0]),round(time.time()-start,1),flush=True)
