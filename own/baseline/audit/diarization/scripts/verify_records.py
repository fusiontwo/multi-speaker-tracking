"""Verify every installed file listed in each dist-info RECORD against its recorded sha256 (detects in-place edits of
installed packages). Shared inodes are hashed once. Usage: python verify_records.py OUT.json env1 env2 ..."""
import base64, csv, hashlib, json, os, sys
from pathlib import Path
E = Path('/home/yereum/speech-official-XyMSS1/env')
cache = {}
def h(p):
    st = os.stat(p)
    k = (st.st_dev, st.st_ino)
    if k not in cache:
        d = hashlib.sha256()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1 << 22), b''):
                d.update(b)
        cache[k] = base64.urlsafe_b64encode(d.digest()).rstrip(b'=').decode()
    return cache[k]
out = {}
for env in sys.argv[2:]:
    sp = next((E / env / 'lib').glob('python3*/site-packages'))
    checked = bad = missing = 0
    bads = []
    for rec in sp.glob('*.dist-info/RECORD'):
        for row in csv.reader(open(rec)):
            if len(row) < 2 or not row[1].startswith('sha256='):
                continue
            p = (sp / row[0]).resolve() if not os.path.isabs(row[0]) else Path(row[0])
            if not p.exists():
                missing += 1
                continue
            checked += 1
            if h(p) != row[1][7:]:
                bad += 1
                if len(bads) < 30:
                    bads.append(str(p.relative_to(sp)) if str(p).startswith(str(sp)) else str(p))
    out[env] = dict(checked=checked, mismatched=bad, missing=missing, mismatched_examples=bads)
    print(env, out[env], flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
