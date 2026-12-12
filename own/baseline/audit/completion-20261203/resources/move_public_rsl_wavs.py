"""Relocate the separately retained public RSL test copy, preserving every consumer path."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from datetime import datetime

sys.path.insert(0,str(Path(__file__).resolve().parent))
from move_public_weights import ROOT,HERE,MOUNT,sha,sync_dir

SOURCE=Path('/dev/shm/.official-rsl2019-5vkzvqnm.partial-boot-restore-20261201')
DEST=MOUNT/'baseline-public/zenodo/4925958/retained-test-copy-20261201'
RECEIPT=HERE/'rsl-public-wavs-transfer.json'

def instant():
    return datetime.now().astimezone().isoformat()

def read(path):
    return json.loads(path.read_bytes())

def unused(p):
    result=subprocess.run(['fuser','-s',str(p)])
    if result.returncode!=1:
        raise RuntimeError(f'File in use or unable to establish idle state: {p}')

def fingerprint(p):
    s=p.lstat()
    return s.st_dev,s.st_ino,s.st_mode,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns

def copy(src,dest,wanted,size):
    tmp=None
    try:
        with src.open('rb') as reader,tempfile.NamedTemporaryFile(dir=DEST,prefix='.rsl-copy-',delete=False) as writer:
            tmp=Path(writer.name)
            digest=hashlib.sha256()
            while block:=reader.read(2**20):
                digest.update(block)
                writer.write(block)
            assert reader.tell()==size and digest.hexdigest()==wanted
            writer.flush()
            os.fsync(writer.fileno())
        assert tmp.stat().st_size==size and sha(tmp)==wanted
        assert not dest.exists()
        tmp.rename(dest)
        sync_dir(DEST)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()

def main():
    official=read(HERE/'rsl-archive-transfer.json')
    checked=read(ROOT/'evidence/inputs/rsl-test-restored-wavs.json')
    assert official['access']=='open' and official['verified_manifest']['sha256']==checked['archive_sha256']
    manifest=read(SOURCE/'manifest.json')
    assert manifest['archive_sha256']==checked['archive_sha256'] and sha(SOURCE/'manifest.json')==checked['archive_manifest_sha256']
    assert manifest['url']==official['verified_manifest']['url']
    byname={Path(r['member']).name:r for r in checked['files']}
    assert len(byname)==80 and {p.name for p in SOURCE.glob('*.wav')}==set(byname)
    assert all(Path(r['member']).parts[:2]==('RSL2019','test_data') and len(Path(r['member']).parts)==3
               and (r['sha256'],r['bytes'])==(byname[Path(r['member']).name]['wav_sha256'],byname[Path(r['member']).name]['bytes']) for r in manifest['files'])
    assert subprocess.check_output(['findmnt','-n','-o','TARGET,FSTYPE','-T',str(MOUNT)],text=True).split()==[str(MOUNT),'ntfs3']
    assert SOURCE.parent==Path('/dev/shm') and not SOURCE.is_symlink() and SOURCE.stat().st_dev!=MOUNT.stat().st_dev
    protected=read(ROOT/'evidence/inputs/directive-protected-20261202.json')['sha256']
    assert len(protected)==100 and all(sha(ROOT/k)==v for k,v in protected.items())
    locked={(ROOT/k).resolve() for k in protected}
    DEST.mkdir(parents=True,exist_ok=True)
    assert DEST.resolve()==DEST and shutil.disk_usage(DEST).free>sum(r['bytes'] for r in byname.values())+2**30
    startfree=shutil.disk_usage(SOURCE).free
    results={}
    for name,r in sorted(byname.items()):
        while int(next(i for i in Path('/proc/meminfo').read_text().splitlines() if i.startswith('MemAvailable:')).split()[1])<int(10.5*2**20):
            time.sleep(5)
        src,dest=SOURCE/name,DEST/name
        assert src.resolve() not in locked and not dest.is_symlink()
        wanted=r['wav_sha256']
        if not src.is_symlink():
            unused(src)
            before=fingerprint(src)
            assert stat.S_ISREG(before[2]) and before[3]==1 and before[4]==r['bytes']
            if dest.exists():
                assert sha(src)==wanted
            else:
                copy(src,dest,wanted,r['bytes'])
            assert sha(dest)==wanted and dest.stat().st_size==r['bytes']
            with tempfile.TemporaryDirectory(prefix='.link-',dir=SOURCE) as work:
                link=Path(work)/name
                link.symlink_to(dest)
                unused(src)
                assert fingerprint(src)==before and link.samefile(dest)
                os.replace(link,src)
            sync_dir(SOURCE)
        assert src.is_symlink() and src.readlink()==dest and sha(src)==wanted
        results[name]=dict(member=r['member'],bytes=r['bytes'],sha256=wanted)
    assert all(sha(ROOT/k)==v for k,v in protected.items())
    result=dict(at=instant(),original=str(SOURCE),ntfs=str(DEST),public_archive_sha256=checked['archive_sha256'],
                bytes=sum(v['bytes'] for v in results.values()),files=results,tmpfs_available_before=startfree,
                tmpfs_available_after=shutil.disk_usage(SOURCE).free,protected_matches=len(protected))
    if not RECEIPT.exists():
        tmp=RECEIPT.with_suffix('.pending');tmp.write_text(json.dumps(result,indent=1)+'\n')
        tmp.replace(RECEIPT)
    print('verified',len(results),result['bytes'],flush=True)

if __name__=='__main__':
    with (SOURCE/'.wav-restore.lock').open('rb') as source_lock,(HERE/'public-transfer.lock').open('a') as path_lock:
        fcntl.flock(path_lock,fcntl.LOCK_EX)
        fcntl.flock(source_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
