"""Reclaim allocated zero extents in native training caches and installation archives."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

d=Path(__file__).resolve().parent
root=(d.parents[1]/'.artifacts').resolve()
paths=list((root/'outputs/phasecoder-1p5m-retrain-20261202/rirring').glob('shard-*.npz'))
paths+=[root/'outputs/phasecoder-1p5m-retrain-20261202/esc50-16k.npz']
for origin in (root/'env',root/'staging/shm-relocated/dixtral-torch210-1000',root/'staging/shm-relocated/dixtral-torch210-1000-independent'):
    for folder,_,files in os.walk(origin):
        paths.extend(Path(folder)/f for f in files if f.endswith(('.a','.bc','.o','.cubin','.fatbin')))
seen=set()
record=d/'sparse-training.jsonl'
if record.is_file():seen.update(x['inode'] for x in map(json.loads,record.read_text().splitlines()))
for p in paths:
    if p.is_symlink() or not p.is_file():continue
    s=p.stat()
    if s.st_ino in seen or s.st_size<1_000_000 or s.st_uid!=os.getuid():continue
    seen.add(s.st_ino)
    if time.time()>1796583911 or shutil.disk_usage(d).free>44_000_000_000:break
    available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable')))
    psi=float(Path('/proc/pressure/memory').read_text().split('full avg10=')[1].split()[0])
    if available<37*2**20 or psi>=.1:break
    ret=subprocess.run(['fallocate','--dig-holes',p],capture_output=True)
    after=p.stat()
    assert (s.st_size,s.st_ino)==(after.st_size,after.st_ino)
    if after.st_mtime_ns!=s.st_mtime_ns:os.utime(p,ns=(after.st_atime_ns,s.st_mtime_ns))
    with record.open('a') as f:print(json.dumps(dict(at=time.time(),path=str(p),inode=s.st_ino,released=(s.st_blocks-after.st_blocks)*512,rc=ret.returncode)),file=f)
