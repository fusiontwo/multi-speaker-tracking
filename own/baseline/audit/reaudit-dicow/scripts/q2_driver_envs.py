"""Re-audit: integrity of the segment driver's environments (diarizen-gpu, diarizen-independent) and lhotse overlays (a, b):
RECORD sha256 of every installed file, unrecorded files, .pth/customize files, distributions vs lock, inode sharing. Read-only."""
import base64, csv, hashlib, json, os
from pathlib import Path
base = Path('/home/yereum/proj/multi-speaker/own/baseline')
root = (base/'.artifacts').resolve()
norm = lambda n: n.lower().replace('_', '-').replace('.', '-')

def lock(name):
    p = base/'locks/environments'/f'{name}.txt'
    out = {}
    if not p.is_file():
        return None
    for line in p.read_text().splitlines():
        line = line.split('#')[0].strip()
        if '==' in line:
            n, v = line.split('==', 1); out[norm(n.split('[')[0].strip())] = v.split(';')[0].strip()
        elif ' @ ' in line:
            n, v = line.split(' @ ', 1); out[norm(n.strip())] = v.strip()
    return out

def audit(sp):
    dists, recorded, bad, missing = {}, set(), [], []
    for meta in sp.glob('*.dist-info'):
        name = version = None
        for line in (meta/'METADATA').read_text(errors='replace').splitlines():
            if line.startswith('Name:') and name is None: name = line.split(':', 1)[1].strip()
            elif line.startswith('Version:') and version is None: version = line.split(':', 1)[1].strip()
        dists[norm(name)] = version
        rec = meta/'RECORD'
        if not rec.is_file(): continue
        for row in csv.reader(rec.open()):
            if not row: continue
            path, digest = row[0], (row[1] if len(row) > 1 else '')
            p = (sp/path).resolve() if not os.path.isabs(path) else Path(path)
            recorded.add(str(p))
            if not digest: continue
            algo, value = digest.split('=', 1)
            if not p.is_file(): missing.append(path); continue
            h = hashlib.new(algo)
            with p.open('rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
            if base64.urlsafe_b64encode(h.digest()).rstrip(b'=').decode() != value: bad.append(path)
    unrec = sorted(str(p.relative_to(sp)) for p in sp.rglob('*') if p.is_file() and str(p.resolve()) not in recorded
                   and '__pycache__' not in p.parts and not p.name.endswith('.pyc'))
    inodes = {(s.st_dev, s.st_ino) for p in sp.rglob('*') if p.is_file() and not p.is_symlink() for s in [p.stat()]}
    return dict(distributions=len(dists), record_mismatches=bad, record_missing=missing, unrecorded=unrec,
                pth=sorted(p.name for p in sp.glob('*.pth')), customize=sorted(str(p.relative_to(sp)) for p in sp.rglob('*customize.py'))), dists, inodes

res, inodes = {}, {}
for name in ('diarizen-gpu', 'diarizen-independent'):
    sp, = (root/'env'/name).glob('lib/python3*/site-packages')
    r, d, inodes[name] = audit(sp)
    want = lock(name)
    r['lock_only'] = sorted(n for n in want if n not in d) if want else 'no lock'
    r['installed_only'] = sorted(n for n in d if want and n not in want)
    r['version_differs'] = sorted((n, d[n], want[n]) for n in want if n in d and d[n] != want[n] and '://' not in want[n]) if want else None
    r['torch'] = d.get('torch')
    res[name] = r
for side in 'ab':
    sp = root/'env'/f'dicow-diarizen-driver-overlay-{side}'
    r, d, inodes[side] = audit(sp)
    r['dists'] = d
    r['sitecustomize_sha256'] = hashlib.sha256((sp/'sitecustomize.py').read_bytes()).hexdigest()
    res[f'overlay-{side}'] = r
res['overlay_a_equals_b_distributions'] = res['overlay-a']['dists'] == res['overlay-b']['dists']
res['inodes_shared'] = {'diarizen-gpu/diarizen-independent': len(inodes['diarizen-gpu'] & inodes['diarizen-independent']),
                        'overlay-a/overlay-b': len(inodes['a'] & inodes['b'])}
(base/'audit/reaudit-dicow/out/q2_driver_envs.json').write_text(json.dumps(res, indent=1)+'\n')
print(json.dumps({k: ({kk: (vv[:10] if isinstance(vv, list) else vv) for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))
