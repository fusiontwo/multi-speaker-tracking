"""Read-only check: are installations A and B separate on disk, and are their installed files unmodified wheels?

Reports shared inodes and symlinks between the two site-packages trees and the two Lightning overlays,
and verifies every RECORD entry (sha256) of every dist-info in each tree.
"""
import base64
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

R = Path('/home/yereum/speech-official-XyMSS1/env')
TREES = {
    'A_site': R / 'lseend/lib/python3.10/site-packages',
    'B_site': R / 'lseend-independent/lib/python3.10/site-packages',
    'A_overlay': R / 'lseend-lightning-overlay',
    'B_overlay': R / 'lseend-independent-lightning-overlay',
}


def walk(root):
    files = {}
    links = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in dirnames + filenames:
            p = Path(dirpath) / name
            if p.is_symlink():
                links.append((str(p.relative_to(root)), os.readlink(p)))
        for name in filenames:
            p = Path(dirpath) / name
            if p.is_symlink():
                continue
            st = p.lstat()
            files[str(p.relative_to(root))] = (st.st_dev, st.st_ino, st.st_nlink)
    return files, links


def record_check(root):
    out = {}
    for info in sorted(root.glob('*.dist-info')):
        rec = info / 'RECORD'
        if not rec.is_file():
            out[info.name] = 'no RECORD'
            continue
        bad, checked, missing = [], 0, []
        for row in csv.reader(rec.read_text().splitlines()):
            if not row or not row[1]:
                continue
            path, digest = row[0], row[1]
            algo, _, value = digest.partition('=')
            target = (root / path).resolve() if not path.startswith('/') else Path(path)
            if not target.exists():
                missing.append(path)
                continue
            h = hashlib.new(algo, target.read_bytes()).digest()
            if base64.urlsafe_b64encode(h).rstrip(b'=').decode() != value:
                bad.append(path)
            checked += 1
        out[info.name] = dict(checked=checked, mismatched=bad, missing=missing)
    return out


result = {}
trees = {k: walk(v) for k, v in TREES.items()}
for k, (files, links) in trees.items():
    multi = sum(1 for v in files.values() if v[2] > 1)
    result[k] = dict(files=len(files), symlinks=links[:50], symlink_count=len(links), files_with_nlink_gt1=multi)
inodes = {k: {v[:2] for v in files.values()} for k, (files, _) in trees.items()}
result['shared_inodes'] = {
    'A_site&B_site': len(inodes['A_site'] & inodes['B_site']),
    'A_overlay&B_overlay': len(inodes['A_overlay'] & inodes['B_overlay']),
    'A_site&B_overlay': len(inodes['A_site'] & inodes['B_overlay']),
    'B_site&A_overlay': len(inodes['B_site'] & inodes['A_overlay']),
    'A_site&A_overlay': len(inodes['A_site'] & inodes['A_overlay']),
}
result['records'] = {k: record_check(v) for k, v in TREES.items()}
summary = {}
for k, recs in result['records'].items():
    summary[k] = dict(dists=len(recs),
                      mismatched={d: r['mismatched'] for d, r in recs.items() if isinstance(r, dict) and r['mismatched']},
                      missing={d: r['missing'][:5] for d, r in recs.items() if isinstance(r, dict) and r['missing']},
                      no_record=[d for d, r in recs.items() if r == 'no RECORD'])
result['record_summary'] = summary
json.dump(result, open(sys.argv[1], 'w'), indent=1)
print(json.dumps({k: result[k] for k in result if k != 'records'}, indent=1)[:6000])
