"""Re-audit: models/dicow equals locks/hub.json 'dicow' (revision c34b64d9...): git blob sha1 of every small file, sha256 of LFS files,
and no extra file.  Read-only; writes audit/reaudit-dicow/out/q1_model_folder.json."""
import hashlib, json
from pathlib import Path
base = Path('/home/yereum/proj/multi-speaker/own/baseline')
folder = (base/'.artifacts/models/dicow').resolve()
lock = json.loads((base/'locks/hub.json').read_bytes())['dicow']
res = dict(id=lock['id'], revision=lock['revision'], folder=str(folder), mismatched=[], missing=[], checked=0)
for name, info in lock['files'].items():
    p = folder/name
    if not p.is_file():
        res['missing'].append(name); continue
    if p.stat().st_size != info['bytes']:
        res['mismatched'].append((name, 'bytes')); continue
    if 'sha256' in info:
        h = hashlib.sha256()
        with p.open('rb') as f:
            for chunk in iter(lambda: f.read(1 << 22), b''):
                h.update(chunk)
        ok = h.hexdigest() == info['sha256']
    else:
        data = p.read_bytes()
        ok = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest() == info['blob']
    res['checked'] += 1
    if not ok:
        res['mismatched'].append(name)
res['extra'] = sorted(p.name for p in folder.iterdir() if p.name not in lock['files'])
(base/'audit/reaudit-dicow/out/q1_model_folder.json').write_text(json.dumps(res, indent=1)+'\n')
print(res)
