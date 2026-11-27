"""Recycle verified tmpfs download blocks only after both RSL archive readers have consumed them."""
import argparse
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import time

from verify_audio_archive import ROOT,SOURCES,fetch_range

BASE=Path(__file__).resolve().parents[1]
MEMORY=Path('/dev/shm')/f'official-rsl-ranges-{os.getuid()}'
LOCKS=ROOT/'staging/rsl2019-ranges'
BLOCK=8<<20
WORKERS=8
RANGE=re.compile(r'(\d{12})-(\d{12})\.([a-f0-9]{64})\.bin')
READERS=('phase-rsl-dev-fractional','phase-rsl-dev-fractional-independent')


def reader_positions():
    positions={}
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            args=proc.joinpath('cmdline').read_bytes().decode().strip('\x00').split('\x00')
            if len(args)<4 or args[1]!=str(BASE/'recipes/phasecoder_rsl_dev.py') or '--fractional-pcm' not in args or '--pilot' in args:
                continue
            output=Path(args[2])
            if output.parent!=ROOT/'outputs' or output.name not in READERS:
                continue
            supplied=output.name
            if supplied in positions:
                raise RuntimeError('Duplicate RSL raw inference reader: '+supplied)
            offsets=[]
            for fd in (proc/'fd').iterdir():
                try:
                    path=Path(os.readlink(fd))
                except FileNotFoundError:
                    continue
                if path.parent==LOCKS and re.fullmatch(r'\d{12}-\d{12}\.lock',path.name):
                    offsets.append(int(path.name[:12]))
            positions[supplied]=dict(pid=int(proc.name),offsets=sorted(offsets))
        except (FileNotFoundError,ProcessLookupError,PermissionError,UnicodeDecodeError):
            continue
    return positions


def reclaim(limit,verify_remote):
    pos=reader_positions()
    if set(pos)!=set(READERS) or any(not v['offsets'] for v in pos.values()):
        return None
    # At most eight futures and one in-memory partially consumed block can precede a fetch.
    cutoff=min(min(v['offsets']) for v in pos.values())-(WORKERS+1)*BLOCK
    assert MEMORY.resolve()==MEMORY and MEMORY.stat().st_uid==os.getuid()
    url,size,md5=SOURCES['rsl2019']
    manifest=json.loads((ROOT/'data/rsl2019-origin/manifest.json').read_bytes())
    assert (size,md5)==(manifest['archive_bytes'],manifest['archive_md5'])
    before=shutil.disk_usage(MEMORY).free
    rows=[]
    verified=None
    for path in sorted(MEMORY.glob('*.bin')):
        match=RANGE.fullmatch(path.name)
        if not match:
            continue
        first,last=map(int,match.groups()[:2])
        if last>=cutoff or first%BLOCK or last-first+1!=BLOCK:
            continue
        lock=LOCKS/f'{first:012d}-{last:012d}.lock'
        with lock.open('rb') as guard:
            try:
                fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            info=path.lstat()
            assert stat.S_ISREG(info.st_mode) and info.st_uid==os.getuid() and info.st_nlink==1 and info.st_size==BLOCK
            with path.open('rb') as src:
                if not rows and verify_remote:
                    prefix=fetch_range(url,size,first,first+65535)
                    assert len(prefix)==65536 and prefix==src.read(65536)
                    verified=dict(start=first,bytes=len(prefix),sha256=hashlib.sha256(prefix).hexdigest())
                    src.seek(0)
                assert hashlib.file_digest(src,'sha256').hexdigest()==match[3]
            path.unlink()
            rows.append(path.name)
        if len(rows)*BLOCK>=limit:
            break
    return dict(time_utc=datetime.now(timezone.utc).isoformat(),reader_positions=pos,consumed_before=cutoff,
                origin=url,archive_md5=md5,archive_sha256=manifest['archive_sha256'],remote_control=verified,
                block_bytes=BLOCK,evicted_blocks=rows,freed_cache_bytes=len(rows)*BLOCK,
                free_tmpfs_before=before,free_tmpfs_after=shutil.disk_usage(MEMORY).free)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--follow',action='store_true')
    args=parser.parse_args()
    journal=ROOT/'logs/rsl-consumed-range-cache.jsonl'
    lock=LOCKS/'consumer-reclamation.lock'
    with lock.open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            if set(reader_positions())!=set(READERS):
                return
            # Preserve space for the two current readers and other baseline processes.
            if shutil.disk_usage(MEMORY).free<7<<30:
                evidence=reclaim(256<<20,not journal.exists())
                if evidence and evidence['evicted_blocks']:
                    with journal.open('a') as out:
                        out.write(json.dumps(evidence)+'\n')
                    print(evidence['freed_cache_bytes'],evidence['free_tmpfs_after'],flush=True)
            if not args.follow:
                return
            time.sleep(15)


if __name__=='__main__':
    main()
