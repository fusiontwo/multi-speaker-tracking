"""Phase 2: the checkpoint files still equal the phase-1 hashes (out/checkpoint_check.json) after the last batch-32 run, and the files are
not modified after phase 1 (mtimes). Usage: python3 -I phase2_checkpoint_recheck.py <artifacts> <baseline> <out.json>"""
import hashlib, json, os, sys
from pathlib import Path
root, base, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3])
p1 = json.loads((base / 'audit/reaudit-diarizen/out/checkpoint_check.json').read_text())
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return h.hexdigest()
res = {}
for key, folder in (('diarizen', 'models/diarizen'), ('diarizen-v2', 'models/diarizen-v2'), ('embedding', 'models/embedding')):
    files = [f for f in p1[key]['files'] if f.get('local')]
    rows = []
    for f in files:
        p = root / folder / f['path']
        rows.append(dict(path=f['path'], equal=sha(p) == f['sha256'], mtime=os.stat(p).st_mtime))
    res[key] = dict(files=len(rows), all_equal=all(r['equal'] for r in rows), newest_mtime=max(r['mtime'] for r in rows), rows=rows)
    print(key, res[key]['files'], res[key]['all_equal'], res[key]['newest_mtime'])
out.write_text(json.dumps(res, indent=1))
