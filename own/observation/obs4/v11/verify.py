"""Integrity checks for the extension. No training, GPU or metrics-dependent selection."""
from pathlib import Path
import csv,json,numpy as np
from v9.freeze import sha
from data.scenes import manifest
def read(p):return json.load(open(p))
def check():
 seen=set()
 for split in ['train','dev','test']:
  meetings=read(f'v9/configs/{split}.json')
  ids=[r['id'] for r in meetings];assert len(set(ids))==len(ids)
  this={k for r in meetings for k in [r['id'],r['room'],*r['spk'],*r['sha'],r['refsha']]}
  assert not seen&this
  seen|=this
  for r in meetings:assert sha(r['annot'])==r['refsha']
  print(split,len(meetings))
 prior=[r for s in ('train','dev','test','confirm') for r in manifest('synth',s)]
 prior+=list(map(json.loads,open('data/manifests/stress.jsonl')))
 ids={v for s in ('train','dev') for r in manifest('synth',s) for v in r['spk']}
 old={v for r in prior for v in r['sha']}
 for p in ['v9/configs/shift.json','v11/configs/fresh.json']:
  for r in read(p):
   assert not ids.intersection(r['spk'])
   assert len(set(r['spk']))==2
   for path,key in zip(r['paths'],r['sha']):
    assert key not in old and sha(path)==key
    old.add(key)
  print('integrity',p)
 for v,dsets in [('v9',['crop','test','n01','shift','aishell']),('v10',['crop','test','n01','shift','aishell']),('v11',['fresh','ami','test','n01','aishell'])]:
  for ds in dsets:
   f=Path(v,'results',ds)
   tab=list(csv.DictReader((f/'paired.csv').open()))
   table={r['model']:r for r in csv.DictReader((f/'summary.csv').open())}
   for k,row in table.items():
    parts=[t for t in tab if t['model']==k]
    assert len(set(t['id'] for t in parts))==len(parts)==int(row['records'])
    for label in ['frames','ref','err','hits','recovered','damage','fp','net','weak','weak_hit']:
     assert sum(int(t[label]) for t in parts)==int(row[label])
    assert int(row['err'])==int(row['ref'])-int(row['hits'])+int(row['fa'])
   print(v,ds,len(table))
 gt=read('v11/audit/rescore.json')
 assert not gt['errors'] and not gt['unanchored']
 for key in ['baseline','v10','v11']:
  p=Path('v11/results')/('paced_gpu_'+key)
  with np.load(p.with_suffix('.npz')) as z:
   if key=='baseline':post=z['base']
   else:assert np.array_equal(z['base'],post)
   assert np.array_equal(z['frame'].ravel(),np.arange(4320))
   assert np.all(z['activity']|(post<.5))
   assert (z['cache']<=264).all() and (z['fifo']<=264).all()
   assert (z['input_through']==z['frame'][:,0]+33).all()
 print('paired sums and paced backbone/posterior invariants OK')
 print('Separate strict action parity test remains documented in v11/audit/README.md')
if __name__=='__main__':check()
