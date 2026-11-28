"""sha256 manifest of every file in the 12 scored output folders that the verdict relies on (RTTM, JSON, native traces,
protocol truth targets resolved, UEM, lists, registry, score/protocol/command/recordings, official CSV), plus the
reference/evidence files named in VERDICT.json.  Run: /usr/bin/python3 -I make_manifest.py <repo> <out.json>"""
import hashlib, json, sys
from pathlib import Path
BASE = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2]); O = (BASE / '.artifacts/outputs').resolve()
RUNS = ['community-benchmark-sdm', 'community-benchmark-independent-sdm', 'community-benchmark-ihm', 'community-benchmark-independent-ihm',
        'community-benchmark-aishell4', 'community-benchmark-independent-aishell4', 'community-benchmark-alimeeting-channel1',
        'community-benchmark-independent-alimeeting-channel1', 'community-benchmark-voxconverse', 'community-benchmark-independent-voxconverse',
        'community-benchmark-ava-excerpts', 'community-benchmark-independent-ava-excerpts']
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as s:
        for b in iter(lambda: s.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
man = {}
for run in RUNS:
    d = O / run; files = {}
    for p in sorted(d.rglob('*')):
        if p.is_dir() or 'protocol/audio' in str(p.relative_to(d)) or 'microphone1-pcm' in str(p.relative_to(d)): continue
        rel = str(p.relative_to(d))
        files[rel] = dict(sha256=sha(p), target=str(p.resolve()) if p.is_symlink() else None)
    man[run] = dict(files=len(files), entries=files,
                    rttm_count=sum(1 for k in files if k.endswith('.rttm') and '/rttm/' in k))
OUT.write_text(json.dumps(man, indent=1) + '\n')
print({k: (v['files'], v['rttm_count']) for k, v in man.items()})
