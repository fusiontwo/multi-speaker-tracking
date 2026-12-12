"""Release only signed transport blocks after both RSL decoders and the source-metadata scan have finished."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess

from reclaim_rsl_disk_prefix import digest, read, save
from reclaim_rsl_read_ranges import BASE, BLOCK, LOCKS, MEMORY, RANGE, READERS, ROOT, reader_positions
from verify_audio_archive import SOURCES, fetch_range

inputs=BASE/'evidence/inputs'
plan_path=inputs/'phase-rsl-completed-cache-plan.json'
done_path=inputs/'phase-rsl-completed-cache-released.json'
locations={'disk':LOCKS,'tmpfs':MEMORY}


def check_sources():
    corpus=read(inputs/'phase-rsl-complete-corpus-inventory.json')
    meta=read(inputs/'phase-rsl-archive-metadata.json')
    assert meta['complete_archive_checked'] and meta['compressed_prefix_or_archive_sha256']==corpus['archive_sha256']
    assert digest(inputs/'phase-rsl-dev-independent.json')==corpus['pair_receipt_sha256']
    assert (meta['archive_url'],meta['archive_bytes'],meta['archive_publisher_md5'])==SOURCES['rsl2019']
    assert corpus['decoded_in_each_environment']==25919
    for role in READERS:
        rec=read(ROOT/'outputs'/role/'recordings.json')
        assert rec['archive_verified'] and rec['recordings']==corpus['decoded_in_each_environment']
    assert not reader_positions()
    for unit in ('official-speech@rsl-primary','official-speech@rsl-independent','official-speech@rsl-source-metadata',
                 'official-phase-rsl-archive-metadata'):
        props=subprocess.check_output(['systemctl','--user','show',unit,'-p','ActiveState','-p','MainPID'],text=True)
        assert 'ActiveState=inactive' in props and 'MainPID=0' in props,unit
    for directory in locations.values():
        assert directory.resolve(strict=True)==directory and directory.stat().st_uid==os.getuid()
    return corpus


def check_block(path,size):
    match=RANGE.fullmatch(path.name)
    assert match and path.parent in locations.values()
    first,last=map(int,match.groups()[:2])
    st=path.lstat()
    assert stat.S_ISREG(st.st_mode) and st.st_uid==os.getuid() and st.st_nlink==1
    assert 0<=first<=last<size and st.st_size==last-first+1 and digest(path)==match[3]
    return first,last


def make_plan(corpus):
    url,size,_=SOURCES['rsl2019']
    rows=[]
    controls={}
    for key,folder in locations.items():
        for path in sorted(folder.glob('*.bin')):
            match=RANGE.fullmatch(path.name)
            if not match:
                continue
            first,last=map(int,match.groups()[:2])
            if first%BLOCK or last!=min(size,first+BLOCK)-1:
                continue  # Leave cache probes with other naming or read granularity in place.
            check_block(path,size)
            assert (LOCKS/(path.name.split('.')[0]+'.lock')).is_file()
            if key not in controls:
                head=fetch_range(url,size,first,min(first+65535,last))
                with path.open('rb') as stream:
                    assert stream.read(len(head))==head
                controls[key]=dict(offset=first,bytes=len(head),remote_sha256=hashlib.sha256(head).hexdigest())
            rows.append(dict(storage=key,name=path.name,bytes=last-first+1))
    assert rows
    save(plan_path,dict(archive_sha256=corpus['archive_sha256'],metadata_sha256=digest(inputs/'phase-rsl-archive-metadata.json'),
                        paired_decode_sha256=corpus['pair_receipt_sha256'],remote_prefixes=controls,blocks=rows))


def release(plan):
    before={k:shutil.disk_usage(p).free for k,p in locations.items()}
    total={k:0 for k in locations}
    for row in plan['blocks']:
        folder=locations[row['storage']]
        name=row['name']
        assert RANGE.fullmatch(name)
        path=folder/name
        with (LOCKS/(name.split('.')[0]+'.lock')).open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if path.exists():
                first,last=check_block(path,SOURCES['rsl2019'][1])
                assert last-first+1==row['bytes']
                path.unlink()
                total[row['storage']]+=row['bytes']
    assert all(not (locations[r['storage']]/r['name']).exists() for r in plan['blocks'])
    save(done_path,dict(plan_sha256=digest(plan_path),bytes_released_this_invocation=total,
                        free_before=before,free_after={k:shutil.disk_usage(p).free for k,p in locations.items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--apply',action='store_true')
    args=p.parse_args()
    with (LOCKS/'consumer-reclamation.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        corpus=check_sources()
        if not plan_path.exists():
            make_plan(corpus)
        plan=read(plan_path)
        assert plan['archive_sha256']==corpus['archive_sha256'] and plan['metadata_sha256']==digest(inputs/'phase-rsl-archive-metadata.json')
        if args.apply and not done_path.exists():
            release(plan)
        print(len(plan['blocks']),read(done_path) if done_path.exists() else 'checked, retained')
