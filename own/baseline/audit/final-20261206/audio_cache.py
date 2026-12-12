"""Keep existing public inputs readable at each path while temporarily releasing redundant RAM copies."""
from pathlib import Path
import json
import os
import shutil
import stat
import sys
import time

here=Path(__file__).resolve().parent
disk=(here.parents[1]/'.artifacts/staging/shm-relocated').resolve()
ram=Path('/dev/shm')
receipt=here/'audio-cache.jsonl'
selected=['official-rsl2019-5vkzvqnm','official-vox-PCmprb','official-ramc-eZQC0s','official-wham-coPzA6','official-nsf-close-QnZLbL']
def identity(p):
    s=p.stat()
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns
def same(a,b):
    with a.open('rb') as x,b.open('rb') as y:
        while True:
            block=x.read(2**20)
            if block!=y.read(2**20):return False
            if not block:return True
def record(data):
    with receipt.open('a') as f:
        print(json.dumps(data),file=f,flush=True)
        os.fsync(f.fileno())
def exchange():
    if (here/'closed.json').exists():return
    for name in selected:
        for p in (ram/name).rglob('*'):
            # Only regenerated private PCM/FLAC input caches. Leave every canonical copy in place.
            if p.suffix not in ('.wav','.flac') or p.is_symlink():continue
            s=p.lstat()
            if not stat.S_ISREG(s.st_mode) or s.st_nlink!=1 or s.st_uid!=os.getuid():continue
            orig=disk/p.relative_to(ram)
            if not orig.is_file():continue
            src=orig.resolve();v=src.stat()
            if v.st_dev==s.st_dev or v.st_size!=s.st_size or v.st_uid!=os.getuid():continue
            old=identity(p);backed=identity(src)
            if not same(p,src):continue
            if old!=identity(p) or backed!=identity(src):continue
            tmp=p.with_name('.baseline-dec06-link-'+p.name)
            tmp.symlink_to(src)
            record(dict(at=time.time(),op='link',path=str(p),canonical=str(src),source_identity=backed,bytes=s.st_size,
                        mode=stat.S_IMODE(s.st_mode),atime=s.st_atime_ns,mtime=s.st_mtime_ns))
            os.replace(tmp,p)
def restore():
    if not receipt.exists():return
    deadline=float(os.environ.get('BASELINE_RESTORE_BY','inf'))
    rate=int(os.environ.get('BASELINE_RESTORE_RATE',0))
    for r in map(json.loads,receipt.read_text().splitlines()):
        if time.time()>=deadline-8:
            record(dict(op='restore_deferred',reason='final reporting cutoff',at=time.time()))
            return
        if r['op']!='link':continue
        p=Path(r['path']);src=Path(r['canonical'])
        if not p.is_symlink() or p.resolve()!=src:continue
        available=int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
        psi=float(Path('/proc/pressure/memory').read_text().splitlines()[1].split()[1].split('=')[1])
        if available-r['bytes']<36*2**30 or psi>=.1:
            record(dict(op='restore_deferred',at=time.time(),available=available,psi=psi,next_path=str(p)))
            return
        if tuple(r['source_identity'])!=identity(src):raise ValueError('Source changed: '+str(src))
        tmp=p.with_name('.baseline-dec06-restore-'+p.name)
        with tmp.open('xb') as f,src.open('rb') as raw:
            shutil.copyfileobj(raw,f,2**20)
            f.flush();os.fsync(f.fileno())
        assert same(tmp,src)
        os.chmod(tmp,r['mode']);os.utime(tmp,ns=(r['atime'],r['mtime']))
        os.replace(tmp,p)
        if rate:time.sleep(min(1.,r['bytes']/rate))
    record(dict(op='restored',at=time.time()))
if __name__=='__main__':
    if sys.argv[1]=='restore':restore()
    else:exchange()
