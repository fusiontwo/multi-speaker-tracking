"""Local checkpoint files vs locks/hub.json and vs the HF trees fetched at the locked revisions (blob oid for small files,
LFS sha256 for weights). Usage: python3 -I checkpoint_check.py <artifacts> <baseline> <hf dir> <out.json>"""
import hashlib, json, sys
from pathlib import Path
root, base, hf, out = map(Path, sys.argv[1:5])
lock = json.loads((base / 'locks/hub.json').read_text())
res = {}
for key, folder, tree in (('diarizen', 'diarizen', 'tree_s80'), ('diarizen-v2', 'diarizen-v2', 'tree_v2'), ('embedding', 'embedding', 'tree_emb')):
    remote = {x['path']: x for x in json.loads((hf / f'{tree}.json').read_text()) if x['type'] == 'file'}
    info = json.loads((hf / f"info_{tree.split('_')[1]}.json").read_text())
    local_dir = root / 'models' / folder
    local = sorted(str(p.relative_to(local_dir)) for p in local_dir.rglob('*') if p.is_file())
    rows, ok = [], True
    for path in sorted(set(local) | set(remote) - {'.gitattributes'}):
        p = local_dir / path
        data = p.read_bytes() if p.is_file() else None
        r = remote.get(path, {})
        lk = lock[key]['files'].get(path, {})
        row = dict(path=path, local=data is not None, remote=bool(r), locked=bool(lk))
        if data is not None:
            row['sha256'] = hashlib.sha256(data).hexdigest()
            row['blob'] = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
            row['bytes'] = len(data)
            if r.get('lfs'):
                row['equal_remote'] = row['sha256'] == r['lfs']['oid'] and len(data) == r['size']
            elif r:
                row['equal_remote'] = row['blob'] == r['oid'] and len(data) == r['size']
            row['equal_lock'] = bool(lk) and lk['bytes'] == len(data) and (lk.get('sha256', row['sha256']) == row['sha256']) and (
                'sha256' in lk or lk['blob'] == row['blob'])
        ok &= bool(row.get('equal_remote')) and bool(row.get('equal_lock'))
        rows.append(row)
        del data
    res[key] = dict(id=lock[key]['id'], locked_revision=lock[key]['revision'], hub_head=info.get('sha'),
                    head_equals_lock=info.get('sha') == lock[key]['revision'], files=rows, all_equal=ok)
json.dump(res, open(out, 'w'), indent=1)
for k, v in res.items():
    print(k, v['id'], 'head==lock', v['head_equals_lock'], 'all files equal (remote+lock)', v['all_equal'],
          [(r['path'], r.get('equal_remote'), r.get('equal_lock')) for r in v['files'] if not (r.get('equal_remote') and r.get('equal_lock'))])
