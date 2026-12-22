"""Transfer under a new radius and held-out utterances; speakers may recur from earlier tests."""
from pathlib import Path
from v9 import shift
from v9.shift import manifest,sf,np,root,json,sha,lock
base=Path('v11')
def freeze():
 seen=[r for s in ('train','dev','test','confirm') for r in manifest('synth',s)]
 seen+=list(map(json.loads,open('data/manifests/stress.jsonl')))+json.load(open('v9/configs/shift.json'))
 used={v for r in seen for v in r['sha']}
 forbid={v for s in ('train','dev') for r in manifest('synth',s) for v in r['spk']}
 files=sorted((root/'librispeech-spatex-train/LibriSpeech/test-clean').glob('*/*/*.flac'))
 rng=np.random.default_rng(41063);rng.shuffle(files)
 group=[];rows=[]
 for f in files:
  sid=f.parent.parent.name
  if sid in forbid or (group and sid==group[0].parent.parent.name) or sf.info(f).frames<38400:continue
  key=sha(f)
  if key in used:continue
  used.add(key);group.append(f)
  if len(group)==2:
   i=len(rows)
   rows.append(dict(id=f'fresh{i:03}',seed=104800+i,spk=[p.parent.parent.name for p in group],paths=list(map(str,group)),sha=list(map(sha,group)),room=f'fresh{i:03}',radius=.062,change=bool(i%2),blocks=16))
   group=[]
  if len(rows)==256:break
 rows=rows[:len(rows)//16*16]
 assert len(rows)>=64
 p=base/'configs/fresh.json';lock(p,json.dumps(rows,indent=2));lock(base/'configs/fresh.sha256',f'{sha(p)}  {p}\n')
 print(len(rows),len({v for r in rows for v in r['spk']}),flush=True)
 return rows
if __name__=='__main__':
 import sys
 if 'run' in sys.argv:
  shift.base=base;shift.freeze=freeze;shift.main()
 else:freeze()
