"""Run from obs4. Resolve a metadata-only cohort BEFORE inspecting any reference transcript."""
from pathlib import Path
from hashlib import sha256
import json,wave
root=Path('v12/holdout')
src=Path('../obs3/assets/notsofar/benchmark-datasets').resolve()
ref=Path('../../proposal/data/supplement').resolve()
md=Path('../../proposal/experiments/E01_dataset_audit/results/20261203T233924KST/source_metadata_cache').resolve()
def sha(p):
    h=sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<19),b''):h.update(b)
    return h.hexdigest()
def load(p):return json.loads(p.read_text())
def lock(p,s):
    if p.exists():assert p.read_text()==s,p
    else:p.write_text(s)
def keys(rows):
    return {x for r in rows for x in (r['id'],r['room'],*r['spk'],*r['sha'],r['refsha'])}
def contents(rows):
    return {x for r in rows for x in (r['id'],*r['sha'],r['refsha'])}
def fingerprint(p):
    return sha256(json.dumps(sorted((e['start_time'],e['end_time'],' '.join(e['text'].casefold().split())) for e in load(p))).encode()).hexdigest()
cfg=Path('v9/configs')
tr,dv,prior=[load(cfg/(s+'.json')) for s in ('train','dev','test')]
blocked=keys(tr+dv)
rows=[]
sources=[]
for d in sorted(src.glob('*/*/MTG/MTG_*')):
    key=d.relative_to(src)
    meta=md/key/'gt_meeting_metadata.json'
    m=load(meta)
    annot=ref/key/'gt_transcription.json'
    paths=[d/'mc_plaza_0'/f'ch{n}.wav' for n in range(7)]
    assert annot.is_file() and all(p.is_file() for p in paths)
    samples=set()
    for p in paths:
        with wave.open(str(p),'rb') as f:
            assert f.getframerate()==16000 and f.getnchannels()==1
            samples.add(f.getnframes())
    assert len(samples)==1
    assert not ({d.name,m['Room'],*m['ParticipantAliases']}&blocked)
    rows.append(dict(id=d.name,room=m['Room'],spk=sorted(m['ParticipantAliases']),paths=list(map(str,paths)),frames=samples.pop(),annot=str(annot),sha=list(map(sha,paths)),refsha=sha(annot)))
    sources.append((meta,sha(meta)))
assert len(rows)==10 and len(contents(rows))==90
assert not (keys(rows)&blocked or contents(rows)&contents(prior))
# Transcript integrity checks on the entire cohort. An inconsistency stops the whole build.
for row in rows:
    entries=load(Path(row['annot']))
    assert {e['speaker_id'] for e in entries}==set(row['spk'])
    assert all(0<=e['start_time']<e['end_time']<=row['frames']/16000 for e in entries),row['id']
fp={fingerprint(Path(r['annot'])) for r in rows}
assert len(fp)==len(rows) and not fp.intersection(fingerprint(Path(r['annot'])) for r in tr+dv+prior)
out=root/'holdout.json'
lock(out,json.dumps(rows,indent=2)+'\n')
lock(root/'holdout.sha256',f'{sha(out)}  {out}\n')
lock(root/'inputs.sha256',''.join(f'{h}  {p}\n' for p,h in sources+[(p,sha(p)) for p in [cfg/'train.json',cfg/'dev.json',cfg/'test.json',Path(__file__).resolve()]]))
print('n',len(rows),'hours',sum(r['frames'] for r in rows)/16000/3600,'prior V9 test overlap',sorted(keys(rows)&keys(prior)),sha(out))
