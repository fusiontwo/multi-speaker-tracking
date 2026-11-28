import hashlib, json, sys
from pathlib import Path
base = Path('/home/yereum/proj/multi-speaker/own/baseline')
paths = [l.strip() for l in sys.stdin if l.strip()]
out = {}
for p in paths:
    q = base/p
    h = hashlib.sha256()
    with q.open('rb') as s:
        for c in iter(lambda: s.read(1 << 22), b''):
            h.update(c)
    out[p] = h.hexdigest()
Path(sys.argv[1]).write_text(json.dumps(out, indent=1)+'\n')
print(len(out))
