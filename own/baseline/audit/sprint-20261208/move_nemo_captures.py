"""Move the five closed allocator captures to the attached volume using their archived hashes."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from move_snapshot import MOUNT, sync_dir, verify


def private_directory(path):
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError(path)


def move_closed_file(source, target, sha256):
    if source.is_symlink():
        if source.readlink() != target:
            raise ValueError(f'Unexpected link at {source}')
    else:
        original = source.lstat()
        if not stat.S_ISREG(original.st_mode) or original.st_nlink != 1:
            raise ValueError(source)
        # The calling inventory binds the source to its pre-transfer digest.
        users = subprocess.run(['fuser', '-s', str(source)], check=False)
        if users.returncode != 1:
            raise RuntimeError(f'Cannot establish that the source is closed: {source}')
        if not target.exists():
            pending = target.with_name(target.name + '.partial')
            fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, 'wb') as output, source.open('rb') as stream:
                os.ftruncate(output.fileno(), 0)
                offset = 0
                while block := stream.read(8 << 20):
                    output.write(block)
                    os.posix_fadvise(stream.fileno(), offset, len(block), os.POSIX_FADV_DONTNEED)
                    offset += len(block)
                    if offset % (64 << 20) == 0:
                        output.flush()
                        os.fdatasync(output.fileno())
                        os.posix_fadvise(output.fileno(), offset - (64 << 20), 64 << 20, os.POSIX_FADV_DONTNEED)
                output.flush()
                os.fsync(output.fileno())
            verify(pending, size=original.st_size, sha256=sha256)
            os.utime(pending, ns=(original.st_atime_ns, original.st_mtime_ns))
            os.replace(pending, target)
            sync_dir(target.parent)
        if not stat.S_ISREG(target.lstat().st_mode):
            raise ValueError(target)
        verify(target, size=original.st_size, sha256=sha256)
        now = source.lstat()
        if (now.st_dev, now.st_ino, now.st_mtime_ns, now.st_ctime_ns) != (
                original.st_dev, original.st_ino, original.st_mtime_ns, original.st_ctime_ns):
            raise RuntimeError(f'Source changed during transfer: {source}')
        link = source.with_name(source.name + '.verified-link')
        if not link.is_symlink():
            link.symlink_to(target)
        if link.readlink() != target:
            raise ValueError(link)
        os.replace(link, source)
        sync_dir(source.parent)
    size = source.stat().st_size
    verify(source, size=size, sha256=sha256)
    return size


def move_capture(source, target, sha256):
    size = move_closed_file(source, target, sha256)
    with zipfile.ZipFile(source) as archive:
        assert any(name.endswith('/data.pkl') for name in archive.namelist())
    return size


def main():
    mount = subprocess.check_output(['findmnt','-nro','UUID,FSTYPE','-M',str(MOUNT)],text=True).split()
    if mount != ['1897C4D00B061E53','ntfs3'] or os.statvfs(MOUNT).f_flag & os.ST_RDONLY:
        raise RuntimeError('Expected the writable attached archive volume')
    inputs = HERE.parent/'practical-20261208/sparse-outputs.jsonl'
    sizes = {}
    for line in inputs.read_text().splitlines():
        row = json.loads(line)
        name = Path(row['path'])
        if name.parent.name in ('nemo-managed-smoke-cu12', 'nemo-managed-smoke-cu13'):
            assert len(name.parts) == 2 and name.name in ('default.pt','managed.pt','oversubscribed.pt')
            sizes[name] = row['sha256']
    assert len(sizes) == 5
    out = HERE.parents[1]/'.artifacts/outputs'
    dest = MOUNT/'baseline-nemo-managed-20261208'
    private_directory(dest)
    receipt = HERE/'nemo-captures-move.json'
    with (dest/'.transfer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = shutil.disk_usage(out).free
        files = []
        for name, sha in sizes.items():
            source, target = out/name, dest/name
            private_directory(target.parent)
            size = move_capture(source, target, sha)
            files.append(dict(original=str(source), destination=str(target), bytes=size, sha256=sha))
        if receipt.exists():
            assert json.loads(receipt.read_bytes())['files'] == files
        else:
            record = dict(source_free_before=before, source_free_after=shutil.disk_usage(out).free,
                          bytes=sum(f['bytes'] for f in files), files=files)
            pending = receipt.with_suffix('.pending')
            pending.write_text(json.dumps(record,indent=2)+'\n')
            pending.replace(receipt)


if __name__ == '__main__':
    main()
