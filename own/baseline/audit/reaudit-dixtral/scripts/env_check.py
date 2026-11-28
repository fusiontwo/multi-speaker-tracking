"""Verify the two pinned Dixtral runtimes: wheel RECORD integrity, versions vs requirements.txt/lock, A/B inode sharing.
Usage: python -I env_check.py <out.json>
"""
import base64
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

BASE = Path('/home/yereum/proj/multi-speaker/own/baseline')
ENVS = {'A': Path('/dev/shm/dixtral-torch210-1000'), 'B': Path('/dev/shm/dixtral-torch210-1000-independent')}
REQ = Path('/home/yereum/speech-official-XyMSS1/src/dixtral/requirements.txt')


def norm(n):
    return re.sub(r'[-_.]+', '-', n).lower()


def check(env):
    root = env.resolve()
    site = next((root/'venv/lib').glob('python*/site-packages'))
    dists, bad, files, inodes, missing = {}, [], 0, {}, []
    for di in sorted(site.glob('*.dist-info')):
        meta = (di/'METADATA').read_text(errors='replace')
        name = re.search(r'^Name: (.+)$', meta, re.M).group(1).strip()
        ver = re.search(r'^Version: (.+)$', meta, re.M).group(1).strip()
        dists[norm(name)] = ver
        rec = di/'RECORD'
        if not rec.exists():
            continue
        for row in csv.reader(rec.open()):
            if len(row) < 3 or not row[1]:
                continue
            p = (site/row[0]).resolve() if not row[0].startswith('/') else Path(row[0])
            if not p.exists():
                if '__pycache__' not in row[0]:
                    missing.append(row[0])
                continue
            algo, _, digest = row[1].partition('=')
            h = hashlib.new(algo)
            with p.open('rb') as s:
                for chunk in iter(lambda: s.read(1 << 22), b''):
                    h.update(chunk)
            got = base64.urlsafe_b64encode(h.digest()).rstrip(b'=').decode()
            files += 1
            if got != digest:
                bad.append(row[0])
            st = p.stat()
            inodes[(st.st_dev, st.st_ino)] = st.st_size
    py = root/'venv/bin/python'
    return dict(root=str(root), site=str(site), python_resolved=str(py.resolve()), dists=dists, record_files=files,
                record_mismatches=bad[:50], n_record_mismatches=len(bad), missing_non_pyc=missing[:20], n_missing=len(missing)), inodes


out = {}
inode = {}
for k, e in ENVS.items():
    out[k], inode[k] = check(e)
shared = set(inode['A']) & set(inode['B'])
out['A_B_shared_inodes'] = len(shared)
out['A_B_shared_bytes'] = sum(inode['A'][i] for i in shared)
out['A_bytes'] = sum(inode['A'].values())
req = {}
for line in REQ.read_text().splitlines():
    m = re.match(r'^([A-Za-z0-9_.\-]+)==(.+)$', line.strip())
    if m:
        req[norm(m.group(1))] = m.group(2)
    elif line.strip():
        req[norm(line.strip())] = None
out['requirements'] = req
for k in ENVS:
    d = out[k]['dists']
    out[k]['requirement_mismatches'] = {n: dict(required=v, installed=d.get(n)) for n, v in req.items()
                                        if d.get(n) is None or (v is not None and d[n] != v and d[n].split('+')[0] != v)}
lock = json.loads((BASE/'locks/dixtral-torch210-cuda.json').read_text())
for k, e in ENVS.items():
    out[k]['installed_json_equals_lock'] = {w: json.loads((e/f'{w}-installed.json').read_text()) == row if (e/f'{w}-installed.json').exists() else None
                                            for w, row in lock['wheels'].items()}
    out[k]['lock_versions_installed'] = {w: out[k]['dists'].get(norm(w)) == row['version'] for w, row in lock['wheels'].items()}
out['lock_wheels'] = {w: dict(version=r['version'], sha256=r['sha256'], filename=r['filename']) for w, r in lock['wheels'].items()}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1)+'\n')
for k in ENVS:
    print(k, out[k]['python_resolved'], 'files', out[k]['record_files'], 'mismatch', out[k]['n_record_mismatches'], 'missing', out[k]['n_missing'],
          'req mismatch', out[k]['requirement_mismatches'], 'lock', all(out[k]['installed_json_equals_lock'].values()), all(out[k]['lock_versions_installed'].values()))
print('shared inodes', out['A_B_shared_inodes'], 'bytes', out['A_B_shared_bytes'], 'of', out['A_bytes'])
