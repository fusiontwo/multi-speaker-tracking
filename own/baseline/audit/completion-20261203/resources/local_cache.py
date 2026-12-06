"""Move only explicitly approved public audio caches to the local SSD and preserve each consuming path."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import stat
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = (ROOT/'.artifacts/data').resolve()
DEST = DATA/'public-audio-cache'
guard = runpy.run_path(str(HERE.parent/'dicow/recovery/boot_guard.py'))
read = lambda path: json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as f:
        h=hashlib.file_digest(f,'sha256').hexdigest()
        os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        return h


def syncdir(d):
    fd=os.open(d,os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def wait_safe():
    while guard['danger'](guard['host']()):
        time.sleep(2)


def relocate(src, dest, expected):
    wait_safe()
    if src.is_symlink():
        assert src.readlink()==dest and dest.is_file() and not dest.is_symlink() and digest(src)==expected
        return
    before=src.stat(follow_symlinks=False)
    assert stat.S_ISREG(before.st_mode) and before.st_nlink==1 and src.parent.stat().st_dev!=dest.parent.stat().st_dev
    assert not dest.is_symlink()
    if not dest.exists():
        assert shutil.disk_usage(dest.parent).free - before.st_size > 43_500_000_000
        with src.open('rb') as f,tempfile.NamedTemporaryFile(dir=dest.parent,delete=False,prefix='.copy-') as o:
            temporary=Path(o.name)
            try:
                h=hashlib.sha256()
                while chunk:=f.read(1024*1024):
                    wait_safe()
                    o.write(chunk)
                    h.update(chunk)
                assert h.hexdigest()==expected and f.tell()==before.st_size
                o.flush()
                os.fchmod(o.fileno(),stat.S_IMODE(before.st_mode))
                os.utime(o.fileno(),ns=(before.st_atime_ns,before.st_mtime_ns))
                os.fsync(o.fileno())
                assert digest(temporary)==expected
                os.link(temporary,dest)
                syncdir(dest.parent)
            finally: temporary.unlink(missing_ok=True)
    else:
        assert dest.stat().st_size==before.st_size and digest(src)==digest(dest)==expected
    assert dest.stat().st_size==before.st_size
    now=src.lstat()
    assert (before.st_dev,before.st_ino,before.st_size,before.st_ctime_ns)==(now.st_dev,now.st_ino,now.st_size,now.st_ctime_ns)
    with tempfile.TemporaryDirectory(dir=src.parent,prefix='.local-link-') as work:
        new=Path(work)/src.name
        new.symlink_to(dest)
        assert new.samefile(dest)
        os.replace(new,src)
    syncdir(src.parent)
    assert src.is_symlink() and src.readlink()==dest and digest(src)==expected


def main():
    rsl=(DATA/'rsl2019-origin').resolve()
    vox=(DATA/'voxconverse').resolve()
    assert rsl==Path('/dev/shm/official-rsl2019-5vkzvqnm') and vox==Path('/dev/shm/official-vox-PCmprb')
    rsl_live=read(HERE/'rsl-live.json')
    assert rsl_live['folder']==str(rsl)
    vhash=digest(vox/'manifest.json')
    assert vhash=='5771d3de8f34c15c5068401fc72a986065bd705541ba778e8eee21f1137b9c1a'
    reference=read(ROOT/'evidence/inputs/rsl-test-restored-wavs.json')
    assert digest(rsl/'manifest.json')==reference['archive_manifest_sha256']
    datasets={'rsl2019':(rsl,rsl_live['sha256'],'*.wav'),
              'voxconverse':(vox/'audio',{v['uid']+'.flac':v['lossless_sha256'] for v in read(vox/'manifest.json')},'*.flac')}
    assert len(datasets['rsl2019'][1])==80 and len(datasets['voxconverse'][1])==232
    assert {Path(v['member']).name:v['wav_sha256'] for v in reference['files']}==datasets['rsl2019'][1]
    protected=read(ROOT/'evidence/inputs/directive-protected-20261202.json')['sha256']
    assert len(protected)==100 and all(digest(ROOT/k)==v for k,v in protected.items())
    excluded={(ROOT/k).resolve() for k in protected}
    assert not DEST.is_symlink() and DEST.resolve()==DEST
    DEST.mkdir(exist_ok=True)
    before=guard['host']()
    free_shm=shutil.disk_usage(rsl).free
    groups={}
    for group,(source,manifest,pattern) in datasets.items():
        assert {p.name for p in source.glob(pattern)}==set(manifest)
        folder=DEST/group
        assert not folder.is_symlink()
        folder.mkdir(exist_ok=True)
        items={}
        for name,expected in sorted(manifest.items()):
            a,b=source/name,folder/name
            assert a.resolve() not in excluded and b not in excluded
            relocate(a,b,expected)
            items[name]=[a.stat().st_size,expected]
        groups[group]=dict(files=items,bytes=sum(v[0] for v in items.values()),count=len(items),
                           consumer=str(source),destination=str(folder))
    assert all(digest(ROOT/k)==v for k,v in protected.items())
    out=HERE/'local-cache.json'
    doc=dict(at=time.time(),groups=groups,protected_matches=100,initial=before,final=guard['host'](),
             tmpfs_delta=shutil.disk_usage(rsl).free-free_shm,vox_manifest_sha256=vhash,rsl_manifest_sha256=reference['archive_manifest_sha256'])
    if out.exists():
        assert read(out)['groups']==groups
    else:
        p=out.with_suffix('.pending')
        p.write_text(json.dumps(doc,indent=1)+'\n')
        p.replace(out)
    print({k:(v['count'],v['bytes']) for k,v in groups.items()},flush=True)


if __name__=='__main__':
    with (HERE/'public-transfer.lock').open('a') as lock,(DATA/'rsl2019-origin/.wav-restore.lock').open('rb') as rsl_lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        fcntl.flock(rsl_lock,fcntl.LOCK_EX)
        main()
