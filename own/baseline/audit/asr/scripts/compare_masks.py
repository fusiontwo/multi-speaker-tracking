#!/usr/bin/env python3
"""Compare A vs B DiariZen RTTM folders: bytes, inode sharing, symlinks, mtimes, recordings.json device info."""
import json, os, sys, time
from pathlib import Path
out = Path('/home/yereum/speech-official-XyMSS1/outputs')
pairs = [(a, b) for a, b in (x.split(':') for x in sys.argv[1:])]
for a, b in pairs:
    A, B = out/a, out/b
    ra = sorted(p.name for p in A.glob('*.rttm')); rb = sorted(p.name for p in B.glob('*.rttm'))
    same = diff = shared = links = 0
    ma = [ (A/n).stat().st_mtime for n in ra]; mb = [(B/n).stat().st_mtime for n in rb]
    for n in set(ra) & set(rb):
        pa, pb = A/n, B/n
        links += pa.is_symlink() + pb.is_symlink()
        if os.stat(pa).st_ino == os.stat(pb).st_ino: shared += 1
        if pa.read_bytes() == pb.read_bytes(): same += 1
        else: diff += 1
    rec_a = (A/'recordings.json').read_bytes() if (A/'recordings.json').exists() else b''
    rec_b = (B/'recordings.json').read_bytes() if (B/'recordings.json').exists() else b''
    ja = json.loads(rec_a) if rec_a else None
    sample = ja[0] if isinstance(ja, list) else (list(ja.items())[0] if isinstance(ja, dict) else None)
    f = lambda v: time.strftime('%m-%d %H:%M', time.localtime(v)) if v else None
    print(json.dumps(dict(A=a, B=b, rttm_A=len(ra), rttm_B=len(rb), identical=same, different=diff, shared_inodes=shared, symlinks=links,
                          recordings_json_identical=rec_a == rec_b, A_mtime=[f(min(ma)) if ma else None, f(max(ma)) if ma else None],
                          B_mtime=[f(min(mb)) if mb else None, f(max(mb)) if mb else None], recordings_sample=str(sample)[:400])))
