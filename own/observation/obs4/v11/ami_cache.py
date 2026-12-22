"""Array1 blind backbone inference and sequential feature extraction."""
from pathlib import Path
from v9.pc import wave,groups
from v9.cache import encode,save
from data.scenes import ring,np,atomic
import sys,json
base=Path('v11')
def rows():return json.load(open(base/'ami/ami.json'))
def extract():
 import torch
 from models.phase import PhaseCoder
 torch.set_num_threads(2)
 m=PhaseCoder()
 for r in rows():
  key=base/'cache'/('ami_'+r['id'])
  pc=Path(str(key)+'_pc.npz')
  if pc.exists():continue
  xyz=ring(8,.10);ids=groups(8,4)[0]
  x=wave(r,'ami').reshape(-1,8)[:,ids]
  windows=np.lib.stride_tricks.sliding_window_view(np.pad(x,((160,0),(0,0))),4000,axis=0)[::3840].swapaxes(1,2)
  z=[m(windows[j:j+16].copy(),xyz[ids]) for j in range(0,len(windows),16)]
  atomic(pc,az=torch.cat([v['az'] for v in z]).numpy().astype('f2'),mid=torch.cat([v['mean'][:,3] for v in z]).numpy().astype('f2'))
  print(pc,len(windows))
def combine():
 for r in rows():
  key='ami_'+r['id']
  with np.load(base/'cache'/(key+'_ac.npz')) as a,np.load(base/'cache'/(key+'_pc.npz')) as z:
   x=wave(r,'ami');p=a['p'].reshape(-1,24,8)
   assert len(x)==len(p)==len(z['mid'])
   save(base/'cache'/(key+'.npz'),encode([x,p,a['h'].astype('f'),a['activity'].astype('f'),z['mid'].astype('f'),z['az'].astype('f')]))
   print(key,len(p))
if __name__=='__main__':
 if sys.argv[1]=='pc':extract()
 elif sys.argv[1]=='ac':
  import v9.acquire as ac
  ac.base=base
  assert json.load(open(base/'configs/ami.json'))==rows()
  ac.run(['ami'],'cuda')
 else:combine()
