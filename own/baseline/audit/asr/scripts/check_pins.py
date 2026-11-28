#!/usr/bin/env python3
"""Check installed distributions (from *.dist-info/METADATA in a site-packages dir) against a requirements.txt."""
import re, sys, json
from pathlib import Path
req, *sps = sys.argv[1:]
pins = {}
for line in open(req):
    line = line.strip()
    if not line or line.startswith('#'): continue
    m = re.match(r'([A-Za-z0-9_.\-]+)\s*(==\s*([^\s;]+))?', line)
    pins[m.group(1)] = m.group(3)
norm = lambda n: re.sub(r'[-_.]+', '-', n).lower()
for sp in sps:
    inst = {}
    for md in Path(sp).glob('*.dist-info/METADATA'):
        name = ver = None
        for l in md.read_text(errors='replace').splitlines():
            if l.startswith('Name:'): name = l.split(':', 1)[1].strip()
            elif l.startswith('Version:'): ver = l.split(':', 1)[1].strip()
            if name and ver: break
        inst[norm(name)] = ver
    out = {}
    for p, v in pins.items():
        got = inst.get(norm(p))
        ok = got is not None and (v is None or got == v or got.split('+')[0] == v and False)
        out[p] = dict(pinned=v, installed=got, exact=(got == v) if v else (got is not None))
    bad = {k: x for k, x in out.items() if not x['exact']}
    print(json.dumps(dict(site_packages=sp, pins=len(pins), exact_matches=sum(x['exact'] for x in out.values()), deviations=bad)))
