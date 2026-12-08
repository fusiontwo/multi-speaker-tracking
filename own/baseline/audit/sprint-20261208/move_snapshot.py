"""Relocate the approved November archive on the attached volume and keep its old path usable."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess

HERE = Path(__file__).resolve().parent
BASE = Path.home() / 'baseline-snapshot-20261125-Wd5Cwo'
MOUNT = Path('/media/yereum/1897C4D00B061E53')
DIGEST = 'b6742c4aa631248ec05f3968f9207c3daf738d5c7fba42edcc4019191872f9fb'
SIZE = 26_131_138_618


def verify(path, *, size=None, sha256=None):
    with path.open('rb') as f:
        if os.fstat(f.fileno()).st_size != (SIZE if size is None else size):
            raise ValueError(f'Archive integrity check failed at {path}')
        # This cold archive exceeds the training worker's RAM allowance. Release
        # just the consumed file pages while reading it on the attached volume.
        digest = hashlib.sha256()
        offset = 0
        while block := f.read(8 << 20):
            digest.update(block)
            os.posix_fadvise(f.fileno(), offset, len(block), os.POSIX_FADV_DONTNEED)
            offset += len(block)
        if digest.hexdigest() != (DIGEST if sha256 is None else sha256):
            raise ValueError(f'Archive integrity check failed at {path}')


def sync_dir(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def move():
    source = BASE / 'store.tar.zst'
    mount = subprocess.check_output(['findmnt','-nro','UUID,FSTYPE','-M',str(MOUNT)],text=True).split()
    if mount != ['1897C4D00B061E53','ntfs3'] or os.statvfs(MOUNT).f_flag & os.ST_RDONLY:
        raise RuntimeError('Expected writable attached NTFS volume')
    directory = MOUNT / BASE.name
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError(directory)
    target = directory / source.name
    before = shutil.disk_usage(BASE).free
    if source.is_symlink():
        if source.readlink() != target:
            raise ValueError('Unexpected source link')
        verify(source)
        return
    if not stat.S_ISREG(source.lstat().st_mode) or source.lstat().st_nlink != 1:
        raise ValueError('Unexpected source archive')
    original = source.stat()
    if os.path.lexists(target):
        if not stat.S_ISREG(target.lstat().st_mode):
            raise ValueError('Unexpected target')
    else:
        pending = directory / 'store.tar.zst.partial'
        with source.open('rb') as inp, pending.open('xb') as out:
            shutil.copyfileobj(inp, out, length=8<<20)
            out.flush()
            os.fsync(out.fileno())
        verify(pending)
        pending.rename(target)
        sync_dir(directory)
    verify(target)
    link = BASE / '.store.tar.zst.verified-link'
    link.symlink_to(target)
    if source.stat() != original:
        # Opening the source can legitimately update atime.
        now = source.stat()
        if (now.st_dev,now.st_ino,now.st_size,now.st_mtime_ns,now.st_ctime_ns) != (
            original.st_dev,original.st_ino,original.st_size,original.st_mtime_ns,original.st_ctime_ns):
            raise ValueError('Source changed while copying')
    link.replace(source)
    sync_dir(BASE)
    verify(source)
    result = dict(bytes=SIZE, sha256=DIGEST, original_path=str(source), destination=str(target),
                  source_free_before=before, source_free_after=shutil.disk_usage(BASE).free)
    (HERE / 'snapshot-move.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    with (BASE / '.archive-transfer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        move()
