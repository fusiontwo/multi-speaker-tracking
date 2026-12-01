#!/usr/bin/env python3
"""Verify every installed file listed in each *.dist-info/RECORD against its recorded sha256 (read-only)."""
import base64, csv, hashlib, json, sys, os
from pathlib import Path
sp = Path(sys.argv[1]); out = Path(sys.argv[2])
res = dict(site_packages=str(sp), distributions=0, files_checked=0, mismatches=[], missing=[], no_hash=0)
for rec in sorted(sp.glob('*.dist-info/RECORD')):
    res['distributions'] += 1
    with rec.open(newline='') as f:
        for row in csv.reader(f):
            if not row or len(row) < 2:
                continue
            path, h = row[0], row[1]
            if not h:
                res['no_hash'] += 1; continue
            p = (sp/path).resolve() if not os.path.isabs(path) else Path(path)
            if '__pycache__' in path:
                continue
            try:
                algo, digest = h.split('=', 1)
                d = hashlib.new(algo)
                with open(sp/path, 'rb') as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b''):
                        d.update(chunk)
                got = base64.urlsafe_b64encode(d.digest()).rstrip(b'=').decode()
                res['files_checked'] += 1
                if got != digest:
                    res['mismatches'].append(path)
            except FileNotFoundError:
                res['missing'].append(path)
out.write_text(json.dumps(res, indent=1))
print(json.dumps({k: (v if not isinstance(v, list) else (len(v), v[:10])) for k, v in res.items()}))
