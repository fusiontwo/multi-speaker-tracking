"""Release authenticated public tmpfs inputs that already have a persistent, byte-identical copy."""
import fcntl
import os
from pathlib import Path
import sys
import time
import json

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import evaluation_cache as ev
cache=ev.cache

def main():
    ev.maintain(20)
    targets={}
    groups=ev.records()
    staged=cache.DATA.parent/'staging/shm-relocated'
    for name in ['ramc','nsf-mixed']:
        for p,(digest,size) in groups[name].items():
            targets[p]=(staged/p.relative_to('/dev/shm'),digest,size)
    own=cache.ROOT.parent
    release=own/'data/notsofar/raw'
    for rel,row in cache.read(cache.DATA.parent/'staging/raw-inputs/nsf-audio.json').items():
        h=row['raw_sha256']
        p=Path(os.environ['XDG_RUNTIME_DIR'])/'speech-official-audio-cache'/h
        dest=release/rel.replace('240629.1_eval_small_with_GT','240825.1_eval_full_with_GT')
        assert (h,row['raw_bytes'])==groups['nsf-raw'][p]
        targets[p]=(dest,h,row['raw_bytes'])
    wham=(cache.DATA/'wham-test').resolve()
    for row in cache.read(wham/'manifest.json')['files']:
        p=wham/row['file']
        dest=staged/p.relative_to('/dev/shm')
        if not dest.is_file():dest=cache.DATA.parent/'staging/wham-test-verified'/p.name
        if dest.is_file():targets[p]=(dest,row['sha256'],p.stat().st_size)
    excluded={(cache.ROOT/p).resolve() for p in cache.read(cache.ROOT/'evidence/inputs/directive-protected-20261202.json')['sha256']}
    before=cache.guard['host']()
    cache.wait_safe=ev.maintain
    completed=0
    for p,(dest,h,size) in targets.items():
        assert p.resolve() not in excluded and dest.resolve() not in excluded
        assert dest.is_file() and not dest.is_symlink() and dest.stat().st_size==size
        cache.relocate(p,dest,h)
        completed+=1
    end=dict(at=time.time(),action='public-tmpfs-duplicate-release',files=completed,logical_bytes=sum(v[2] for v in targets.values()),before=before,after=cache.guard['host'](),headers=ev.verify_consumer_audio())
    with (HERE/'events.jsonl').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.write(json.dumps(end)+'\n');f.flush();os.fsync(f.fileno())
    print(end,flush=True)

if __name__=='__main__':
    with (HERE/'admission.lock').open('a') as lock,(HERE/'public-transfer.lock').open('a') as public:
        fcntl.flock(lock,fcntl.LOCK_EX);fcntl.flock(public,fcntl.LOCK_EX);main()
