from pathlib import Path
import json,hashlib, soundfile as sf
from data.scenes import manifest
def sha(p):
 with open(p,'rb') as f:
  h=hashlib.sha256()
  for block in iter(lambda:f.read(1<<20),b''):h.update(block)
  return h.hexdigest()
base=Path('v9')
def lock(p,t):
 if p.exists():assert p.read_text()==t
 else:p.write_text(t)
def row(d):
 m=json.load(open(d/'gt_meeting_metadata.json'))
 paths=[d/'mc_plaza_0'/f'ch{k}.wav' for k in range(7)]
 annot=d/'gt_transcription.json'
 ns=[sf.info(p).frames for p in paths]
 assert min(ns)==max(ns) and all(sf.info(p).samplerate==16000 for p in paths)
 return dict(id=d.name,room=m['Room'],spk=sorted(m['ParticipantAliases']),paths=list(map(str,paths)),sha=list(map(sha,paths)),annot=str(annot),refsha=sha(annot),frames=ns[0])
def main():
 files=sorted(Path('../../proposal/data/supplement').resolve().glob('*/*/MTG/*/mc_plaza_0/ch0.wav'))
 test=[row(f.parent.parent) for f in files if (f.parent.parent/'gt_meeting_metadata.json').exists() and (f.parent.parent/'gt_transcription.json').exists()]
 assert len(test)==13
 for r in test:r.update(start=(r['frames']//7680-50)*3840,blocks=100)
 dev=manifest('real','dev')
 train=manifest('real','train')
 # Expand to all other eval rooms whose participants do not appear in dev/test.
 avoid={i for r in dev+test for i in r['spk']}
 used={r['id'] for r in train}
 for f in sorted(Path('../../data/notsofar/raw/benchmark-datasets').resolve().glob('*/*/MTG/*/gt_meeting_metadata.json')):
  m=json.load(open(f))
  if f.parent.name in used or avoid.intersection(m['ParticipantAliases']):continue
  train.append(row(f.parent))
 seen=set()
 names=[]
 for split,rows in [('test',test),('dev',dev),('train',train)]:
  keys=set(k for r in rows for k in [r['id'],r['room'],*r['spk'],*r['sha'],r['refsha']])
  assert not seen.intersection(keys);seen.update(keys)
  p=base/'configs'/f'{split}.json'
  lock(p,json.dumps(rows,indent=2))
  names.append(f'{sha(p)}  {p}\n')
  print(split,len(rows),len({r['room'] for r in rows}),len({s for r in rows for s in r['spk']}),sum(sf.info(r['paths'][0]).duration for r in rows),flush=True)
 lock(base/'configs/split.sha256',''.join(names))
if __name__=='__main__':main()
