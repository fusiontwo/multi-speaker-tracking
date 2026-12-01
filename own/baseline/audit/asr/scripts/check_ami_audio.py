#!/usr/bin/env python3
"""sha256 of local AMI test WAVs vs recorded provenance manifests; also confirm the cutsets point at these files."""
import hashlib, json, gzip
from pathlib import Path
d = Path('/home/yereum/speech-official-XyMSS1/data')
origin = {Path(f['member']).name: f['sha256'] for f in json.loads((d/'ami-sdm-origin/manifest.json').read_bytes())['files']}
ihm = {Path(r['file']).name: r['sha256'] for r in json.loads((d/'ami/manifest.json').read_bytes()) if r['channel'] == 'ihm'}
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 22), b''): h.update(c)
    return h.hexdigest()
res = {}
for name, man, cut in (('sdm', origin, 'manifests/ami/ami-sdm_cutset_test.jsonl.gz'), ('ihm', ihm, 'manifests/ami/ami-ihm-mix_cutset_test.jsonl.gz')):
    with gzip.open(d/cut, 'rt') as f:
        cuts = [json.loads(l) for l in f]
    srcs = sorted({s['source'] for c in cuts for s in c['recording']['sources']})
    ok = bad = 0; missing = []
    for s in srcs:
        n = Path(s).name
        if n not in man: missing.append(n); continue
        if sha(s) == man[n]: ok += 1
        else: bad += 1
    res[name] = dict(cuts=len(cuts), sources=len(srcs), sha_match=ok, sha_mismatch=bad, not_in_manifest=missing, example=srcs[0])
print(json.dumps(res, indent=1))
