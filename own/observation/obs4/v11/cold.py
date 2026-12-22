"""Cold-start diagnostic only, not a substitute for full-recording scoring."""
import json
import numpy as np
from pathlib import Path
from evaluation.score import reference,mapped,identity
mask,ref,ids=reference(272701,False)
root=Path('v11/results')
def score(y,h):
 m=identity(y,h);est=mapped(y,h,m)
 diff=h.sum(1)-y.sum(1)
 miss=int((-diff).clip(0).sum());fa=int(diff.clip(0).sum())
 conf=int(np.minimum(y.sum(1),h.sum(1)).sum()-(est&y).sum())
 return dict(der=(miss+fa+conf)/int(y.sum()),miss=miss,fa=fa,conf=conf,ref=int(y.sum()),slots={ids[i]:int(j) for i,j in zip(*m[:2]) if y[:,i].any()})
out={}
for mode in ['cpu_fp32','cpu_q8','gpu_baseline','gpu_v10','gpu_v11']:
 with np.load(root/f'paced_{mode}.npz') as z:
  frame=z['frame'].ravel()+6000
  assert mask[frame].all()
  y=ref[frame-np.flatnonzero(mask)[0]]
  h=z['activity'].reshape(-1,8)
  s=score(y,h)
  out[mode]=dict(n=len(frame),decision=s,native=score(y,z['base'].reshape(-1,8)>=.5))
  if mode=='cpu_fp32':fp=h.copy()
  if mode=='cpu_q8':
   # Minimize activity XOR after permuting all slots, including unused ones.
   assert fp.shape==h.shape
   out[mode].update(flips=int((fp!=h).sum()),aligned_flips=int((fp!=mapped(fp,h,identity(fp,h))).sum()))
  print(mode,round(s['der']*100,3),s['ref'],s['slots'],out[mode].get('aligned_flips',''))
(root/'cold.json').write_text(json.dumps(out,indent=2))
