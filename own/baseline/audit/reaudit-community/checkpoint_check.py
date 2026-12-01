"""Hash every file of the local Community-1 checkpoint; compare with locks/hub.json (sha256, bytes, git blob ids)."""
import hashlib, json, sys
from pathlib import Path
BASE = Path(sys.argv[1]); out = Path(sys.argv[2])
root = (BASE/'.artifacts/models/community').resolve()
lock = json.load(open(BASE/'locks/hub.json'))['community']
res = dict(model_root=str(root), revision=lock['revision'], files={})
local = sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file())
res['local_files'] = local
res['lock_files'] = sorted(lock['files'])
res['same_file_set'] = local == sorted(lock['files'])
for name, meta in lock['files'].items():
    data = (root/name).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if 'sha256' in meta:
        pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{sha}\nsize {len(data)}\n".encode()
        blob = hashlib.sha1(b'blob %d\0' % len(pointer) + pointer).hexdigest()
    else:
        blob = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
    res['files'][name] = dict(sha256=sha, bytes=len(data), git_blob=blob,
        sha256_ok=meta.get('sha256', sha) == sha, bytes_ok=meta['bytes'] == len(data), blob_ok=meta['blob'] == blob)
res['all_ok'] = res['same_file_set'] and all(v['sha256_ok'] and v['bytes_ok'] and v['blob_ok'] for v in res['files'].values())
out.write_text(json.dumps(res, indent=1) + '\n')
print(json.dumps({k: (v['sha256_ok'], v['bytes_ok'], v['blob_ok']) for k, v in res['files'].items()}, indent=0), res['same_file_set'], res['all_ok'])
