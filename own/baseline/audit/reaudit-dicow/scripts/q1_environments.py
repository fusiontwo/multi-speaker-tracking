"""Re-audit: are the two official DiCoW installations what they claim (read-only)?

For env/dicow-official-torch270 (A) and -b (B): every installed distribution vs the lock file, every file listed in each
dist-info RECORD re-hashed (sha256), files under site-packages not listed in any RECORD (possible injected modules, .pth,
sitecustomize), and inode sharing between A and B.  Writes audit/reaudit-dicow/out/q1_environments.json.
"""
import base64
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

base = Path('/home/yereum/proj/multi-speaker/own/baseline')
root = (base/'.artifacts').resolve()
ENVS = {'a': root/'env/dicow-official-torch270', 'b': root/'env/dicow-official-torch270-b'}
lock = base/'locks/environments/dicow-official-torch270.txt'


def norm(name):
    return name.lower().replace('_', '-').replace('.', '-')


def lock_entries():
    out = {}
    for line in lock.read_text().splitlines():
        line = line.split('#')[0].strip()
        if not line or line.startswith('-'):
            continue
        if '==' in line:
            n, v = line.split('==', 1)
            out[norm(n.split('[')[0].strip())] = v.split(';')[0].strip()
        elif ' @ ' in line:
            n, v = line.split(' @ ', 1)
            out[norm(n.strip())] = v.strip()
    return out


def audit(env):
    sp, = env.glob('lib/python3*/site-packages')
    dists, recorded, mismatched, missing = {}, set(), [], []
    for meta in sp.glob('*.dist-info'):
        name = version = None
        for line in (meta/'METADATA').read_text(errors='replace').splitlines():
            if line.startswith('Name:') and name is None:
                name = line.split(':', 1)[1].strip()
            elif line.startswith('Version:') and version is None:
                version = line.split(':', 1)[1].strip()
            if name and version:
                break
        dists[norm(name)] = version
        rec = meta/'RECORD'
        if not rec.is_file():
            continue
        for row in csv.reader(rec.open()):
            if not row:
                continue
            path, digest = row[0], row[1] if len(row) > 1 else ''
            p = (sp/path).resolve() if not os.path.isabs(path) else Path(path)
            recorded.add(str(p))
            if not digest:
                continue
            algo, value = digest.split('=', 1)
            if not p.is_file():
                missing.append(path)
                continue
            h = hashlib.new(algo)
            with p.open('rb') as f:
                for chunk in iter(lambda: f.read(1 << 20), b''):
                    h.update(chunk)
            if base64.urlsafe_b64encode(h.digest()).rstrip(b'=').decode() != value:
                mismatched.append(path)
    unrecorded = []
    for p in sp.rglob('*'):
        if p.is_file() and str(p.resolve()) not in recorded and '__pycache__' not in p.parts and not p.name.endswith('.pyc'):
            unrecorded.append(str(p.relative_to(sp)))
    pth = sorted(str(p.relative_to(sp)) for p in sp.glob('*.pth'))
    custom = sorted(str(p.relative_to(sp)) for p in sp.rglob('*customize.py'))
    inodes = {(s.st_dev, s.st_ino) for p in sp.rglob('*') if p.is_file() and not p.is_symlink() for s in [p.stat()]}
    return dict(site_packages=str(sp), distributions=len(dists), dists=dists, record_mismatches=mismatched, record_missing=missing,
                unrecorded_files=sorted(unrecorded), pth_files=pth, customize_files=custom), inodes


want = lock_entries()
result = {}
inodes = {}
for k, env in ENVS.items():
    r, inodes[k] = audit(env)
    d = r.pop('dists')
    r['lock_only'] = sorted(n for n in want if n not in d)
    r['installed_only'] = sorted(n for n in d if n not in want)
    r['version_differs'] = sorted((n, d[n], want[n]) for n in want if n in d and d[n] != want[n] and '://' not in want[n])
    r['torch'] = d.get('torch')
    r['transformers'] = d.get('transformers')
    r['accelerate'] = d.get('accelerate')
    r['lhotse'] = d.get('lhotse')
    r['meeteval'] = d.get('meeteval')
    r['_d'] = d
    result[k] = r
result['same_distributions_a_b'] = result['a']['_d'] == result['b']['_d']
for k in 'ab':
    result[k].pop('_d')
result['inodes_shared_a_b'] = len(inodes['a'] & inodes['b'])
result['lock_entries'] = len(want)
result['interpreters'] = {k: os.path.realpath(env/'bin/python') for k, env in ENVS.items()}
(base/'audit/reaudit-dicow/out/q1_environments.json').write_text(json.dumps(result, indent=1)+'\n')
print(json.dumps({k: ({kk: (vv if not isinstance(vv, list) else vv[:15]) for kk, vv in v.items()} if isinstance(v, dict) else v)
                  for k, v in result.items()}, indent=1))
