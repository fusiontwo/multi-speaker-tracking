"""Keep an exclusive model launch from overlapping a decode that outlived its lightweight GPU host."""
import fcntl
import os
from pathlib import Path
import sys


def ancestor_pids():
    pids=set()
    pid=os.getpid()
    while pid>1:
        pids.add(pid)
        pid=int((Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[1])
    return pids


def owns_lock(path,pids):
    info=path.stat()
    key=(os.major(info.st_dev),os.minor(info.st_dev),info.st_ino)
    for line in Path('/proc/locks').read_text().splitlines():
        fields=line.split()
        if fields[1:4]!=['FLOCK','ADVISORY','WRITE'] or int(fields[4]) not in pids:
            continue
        major,minor,inode=fields[5].split(':')
        if (int(major,16),int(minor,16),int(inode))==key:
            return True
    return False


def main():
    root = (Path(__file__).resolve().parents[1] / '.artifacts').resolve()
    main_lock = root / 'large-gpu.lock'
    parents = ancestor_pids()
    if main_lock.exists() and owns_lock(main_lock, parents):
        for name in ('arraydps-colocated-gpu.lock', 'arraydps-first-trial-side.lock'):
            side_lock = root / name
            if not side_lock.exists() or owns_lock(side_lock, parents):
                continue
            fd = os.open(side_lock, os.O_RDONLY)
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f'Waiting for the active decode using {name} before exclusive inference.', flush=True)
                fcntl.flock(fd, fcntl.LOCK_SH)
            os.set_inheritable(fd, True)
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__=='__main__':
    main()
