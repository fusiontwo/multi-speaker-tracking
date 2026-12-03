import gzip, hashlib, json
from pathlib import Path
out=Path(__file__).resolve().parent
base=out.parents[2]
def read(p): return json.loads(p.read_bytes())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
spec=read(out.parent/'asr-results.json')
items={}
for name, corpus, selected in [('ami','ami-sdm','sdm_ES2004d-7-7'),('plaza','nsf','sdm_MTG_32069_sc_plaza_0-61')]:
    manifest=base/spec[corpus]['manifest']
    assert sha(manifest)==spec[corpus]['manifest_sha256']
    with gzip.open(manifest) as stream:
        row=next(c for c in map(json.loads,stream) if c['id']==selected)
    for s in row['supervisions']:
        for field in ['alignment','custom','language']:
            s.pop(field,None)
        s['text']=''
    p=out/(name+'.jsonl.gz')
    with gzip.open(p,'xt') as f: f.write(json.dumps(row)+'\n')
    items[name]=dict(id=selected,start=row['start'],duration=row['duration'],speakers=sorted({s['speaker'] for s in row['supervisions']}),
                     manifest_sha256=sha(manifest),sanitized_sha256=sha(p))
(out/'items.json').write_text(json.dumps(items,indent=2)+'\n')
