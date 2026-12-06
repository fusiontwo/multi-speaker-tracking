"""Preserve old staging names as links to the verified, persistent public audio cache."""
from pathlib import Path
import os, json, hashlib, fcntl, shutil
from datetime import datetime

here=Path(__file__).resolve().parent
record=json.loads((here/'local-cache.json').read_bytes())
art=(here.parents[2]/'.artifacts').resolve()
def sync(path):
    fd=os.open(path,os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
with (here/'public-transfer.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    before=shutil.disk_usage(art).free
    replaced=0
    total=0
    for group in record['groups'].values():
        canonical=Path(group['destination'])
        staged=art/'staging/shm-relocated'/Path(group['consumer']).relative_to('/dev/shm')
        for name,(size,expected) in group['files'].items():
            p=staged/name
            q=canonical/name
            assert q.is_file() and q.resolve()==q and q.stat().st_size==size
            if p.is_symlink():
                assert p.resolve()==q
                continue
            stat=p.stat()
            assert stat.st_nlink==1 and stat.st_size==size and digest(p)==digest(q)==expected
            tmp=p.with_name(p.name+'.verified-cache-link')
            if tmp.is_symlink():assert tmp.resolve()==q
            else:tmp.symlink_to(q)
            assert p.stat()==stat or (p.stat().st_ino,p.stat().st_mtime_ns,p.stat().st_size)==(stat.st_ino,stat.st_mtime_ns,size)
            os.replace(tmp,p)
            sync(p.parent)
            assert p.samefile(q)
            total+=size
            replaced+=1
    data=dict(at=datetime.now().astimezone().isoformat(),action='coalesced-public-audio-staging',files=replaced,logical_bytes=total,
              before=before,after=shutil.disk_usage(art).free)
    with (here/'events.jsonl').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.write(json.dumps(data)+'\n');f.flush();os.fsync(f.fileno())
    print(data)
