"""Post hoc sensitivity. Preserve fixed outputs and all original segment scores."""
from pathlib import Path
import json,csv
import numpy as np
from scipy.optimize import linear_sum_assignment
def measure(y,h):
 inter=y.astype('f').T@h.astype('f')
 a,b=linear_sum_assignment(-inter)
 hits=int(inter[a,b].sum())
 n=y.sum(1);k=h.sum(1)
 miss=int((n-k).clip(0).sum());false=int((k-n).clip(0).sum())
 return np.array([int(n.sum()),int(n.sum())-hits+false,miss,false,int(n.sum())-hits-miss])
rng=np.random.default_rng(411)
for scope in ['crop','test']:
 results=[]
 for r in json.load(open('v9/configs/test.json')):
  samples=(r['frames']+159)//160
  centers=(np.arange(samples)+.5)/100
  ref=np.zeros((samples,len(r['spk'])),bool)
  for ann in json.load(open(r['annot'])):
   for word,t,u in ann['word_timing']:
    a,b=np.searchsorted(centers,[t,u]);ref[a:b,r['spk'].index(ann['speaker_id'])]=1
  if scope=='crop':
   j=r['start']//160;ref=ref[j:j+2400]
  y={}
  for ver,models in [('v9',['nemotron','tuned','late','concat','m5','route']),('v10',['B','route','acoustic','no_phase']),('v11',['route','B_gate'])]:
   if ver=='v11' and scope=='crop':continue
   with np.load(f"{ver}/results/{scope}_{r['id']}.npz") as z:
    for m in models:
     h=np.unpackbits(z['hyp_'+m],axis=2).reshape(-1,8).astype(bool)[:len(ref)]
     y[ver+'_'+m]=measure(ref,h)
  results.append(y)
 w=rng.multinomial(13,np.ones(13)/13,size=5000)
 out=Path('v11/results')/('word_'+scope+'.csv')
 with out.open('w') as f:
  writer=csv.writer(f);writer.writerow(['model','ref','err','miss','fa','conf','der_pct','delta_pp','low','high'])
  for m in results[0]:
   matrix=np.stack([r[m] for r in results]);t=matrix.sum(0)
   diff=matrix[:,1]-[r['v9_nemotron'][1] for r in results]
   lo,hi=np.percentile(100*(w@diff)/(w@matrix[:,0]),[2.5,97.5])
   writer.writerow([m,*t,100*t[1]/t[0],100*diff.sum()/t[0],lo,hi])
   print(scope,m,round(100*t[1]/t[0],3),round(lo,3),round(hi,3))
