"""Write SHA-256 evidence after verifying every release file against its locked identity."""
import hashlib
import json
from pathlib import Path
import subprocess

from fetch_hub import BASE, LOCK, verify

root=(BASE/'.artifacts').resolve()
rows=[]
for model,spec in LOCK.items():
    for name,entry in spec['files'].items():
        path=root/'models'/model/name
        digest=verify(path,entry)
        rows.append(dict(model=model,file=name,sha256=digest,bytes=path.stat().st_size,
                         source=spec['id'],revision=spec['revision'],verification='LFS SHA-256' if 'sha256' in entry else 'Git blob'))
for rel,entry in json.loads((BASE/'locks/direct.json').read_text()).items():
    model,name=rel.split('/',1)
    path=root/'models'/rel
    with path.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    assert (digest,path.stat().st_size)==(entry['sha256'],entry['bytes'])
    rows.append(dict(model=model,file=name,sha256=digest,bytes=path.stat().st_size,source=entry['url'],
                     revision=None,verification='two independent downloads from author URL, ZIP CRC'))
for model,files in json.loads((BASE/'locks/git-weights.json').read_text()).items():
    src=root/'src'/model
    for name,entry in files.items():
        path=src/name
        blob=subprocess.check_output(['git','-C',str(src),'rev-parse',f'HEAD:{name}'],text=True).strip()
        assert blob==entry['git_blob']
        digest=verify(path,dict(bytes=entry['bytes'],blob=blob))
        assert digest==entry['sha256']
        rows.append(dict(model=model,file=name,sha256=digest,bytes=entry['bytes'],source=str(src.name),
                         revision=blob,verification='upstream Git tree and blob'))
(BASE/'evidence/releases.json').write_text(json.dumps(rows,indent=2)+'\n')
print(len(rows),'verified files')
