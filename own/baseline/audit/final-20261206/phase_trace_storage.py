"""Keep the current phase diagnostics' JSON bytes in durable zstd files and readable RAM views."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import time
D=Path(__file__).resolve().parent
root=D/'phase'
ram=Path('/dev/shm/baseline-phase-curves-20261206')
archive=D/'phase-trace-storage'
def allowed():
    mem=int(next(v.split()[1] for v in Path('/proc/meminfo').read_text().splitlines() if v.startswith('MemAvailable:')))*1024
    psi=float(Path('/proc/pressure/memory').read_text().splitlines()[1].split()[1].split('=')[1])
    return mem>37*2**30 and psi<.1
def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.pending')
    with tmp.open('wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    tmp.replace(path)
def codec(mode,data):
    args=['zstd','-q','-d' if mode=='d' else '-8','-c']
    return subprocess.run(args,input=data,capture_output=True,check=True).stdout
def hydrate():
    for z in archive.rglob('*.json.zst'):
        r=z.relative_to(archive).with_suffix('');dst=ram/r
        if not dst.is_file():write(dst,codec('d',z.read_bytes()))
def run():
    if not allowed():return
    n=stored=saved=0
    for p in sorted(root.glob('*/curve-*.json'))+sorted(root.glob('rotation-pairs/*/curve-*.json')):
        if p.is_symlink() or not allowed():continue
        if not ((p.parent/'endpoint.json').exists() or (p.parent/'dev.json').exists()):continue
        raw=p.read_bytes();packed=codec('c',raw)
        if shutil.disk_usage(root).free-len(packed)-65536<43_500_000_000:return
        r=p.relative_to(root);z=archive/r.with_suffix('.json.zst');dst=ram/r
        write(z,packed);assert codec('d',z.read_bytes())==raw
        write(dst,raw)
        ref=p.with_suffix('.ram-link');ref.symlink_to(dst);ref.replace(p)
        n+=1;stored+=z.stat().st_size;saved+=len(raw)-len(packed)
    if n:
        with (D/'trace-storage.jsonl').open('a') as f:print(json.dumps(dict(at=time.time(),count=n,stored=stored,saved=saved)),file=f)
if __name__=='__main__':
    if sys.argv[1:] == ['hydrate']:hydrate()
    else:run()
