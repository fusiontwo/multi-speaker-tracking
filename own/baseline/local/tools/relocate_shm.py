"""Move RAM-backed staging folders from /dev/shm to the artifact disk, keeping every path valid.

    python3 tools/relocate_shm.py move NAME [NAME ...]     # copy, verify, atomically swap in a symlink
    python3 tools/relocate_shm.py release NAME [NAME ...]  # delete the swapped-out RAM copy (after the checks passed)
    python3 tools/relocate_shm.py restore NAME [NAME ...]  # undo a move whose RAM copy still exists

`move` copies /dev/shm/NAME to .artifacts/staging/shm-relocated/NAME (cp -a), compares every entry (relative path, type,
size, SHA-256 of regular files, target of symbolic links), then exchanges the directory and a symlink to the disk copy
with renameat2(RENAME_EXCHANGE), so no process ever sees the path missing.  The RAM copy is kept as /dev/shm/.NAME.ram
until `release`.  Processes that already hold files open keep reading the RAM copy until they close them.
Nothing is deleted except a RAM copy whose disk copy has been verified.  Records go to shm-relocated/RELOCATED.json.
"""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

SHM = Path('/dev/shm')
root = (Path(__file__).resolve().parents[1]/'.artifacts').resolve()
target_root = root/'staging/shm-relocated'
record_file = target_root/'RELOCATED.json'
libc = ctypes.CDLL('libc.so.6', use_errno=True)
AT_FDCWD, RENAME_EXCHANGE = -100, 2


def exchange(a, b):
    if libc.renameat2(AT_FDCWD, os.fsencode(a), AT_FDCWD, os.fsencode(b), RENAME_EXCHANGE) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), f'{a} <-> {b}')


def inventory(top):
    entries = {}
    for directory, folders, files in os.walk(top, followlinks=False):
        base = Path(directory)
        for name in folders + files:
            path = base/name
            key = str(path.relative_to(top))
            if path.is_symlink():
                entries[key] = ('link', os.readlink(path))
            elif path.is_dir():
                entries[key] = ('dir', None)
            else:
                with path.open('rb') as stream:
                    entries[key] = ('file', path.stat().st_size, hashlib.file_digest(stream, 'sha256').hexdigest())
    return entries


def records():
    return json.loads(record_file.read_bytes()) if record_file.is_file() else {}


def save(data):
    pending = record_file.with_suffix('.pending')
    pending.write_text(json.dumps(data, indent=2, sort_keys=True)+'\n')
    pending.replace(record_file)


mode, names = sys.argv[1], sys.argv[2:]
assert mode in ('move', 'release', 'restore') and names
target_root.mkdir(parents=True, exist_ok=True)
for name in names:
    assert '/' not in name and not name.startswith('.')
    live, ram, disk = SHM/name, SHM/f'.{name}.ram', target_root/name
    data = records()
    if mode == 'move':
        if live.is_symlink():
            print(name, 'already a link to', os.readlink(live))
            continue
        assert live.is_dir() and not ram.exists()
        started = time.time()
        if not disk.exists():
            subprocess.run(['cp', '-a', str(live), str(disk)], check=True)
        first, second = inventory(live), inventory(disk)
        if first != second:
            missing = sorted(set(first) ^ set(second))[:5]
            changed = [k for k in first if k in second and first[k] != second[k]][:5]
            raise SystemExit(f'{name}: copy differs (missing {missing}, changed {changed}); nothing swapped')
        link = SHM/f'.{name}.link'
        if link.is_symlink():
            link.unlink()
        link.symlink_to(disk)
        exchange(link, live)  # live is now the symlink, link holds the RAM directory
        link.rename(ram)
        size = sum(v[1] for v in first.values() if v[0] == 'file')
        data[name] = dict(moved=time.strftime('%Y-%m-%dT%H:%M:%S'), disk=str(disk), entries=len(first), bytes=size,
                          sha256_of_inventory=hashlib.sha256(json.dumps(sorted(first.items())).encode()).hexdigest(),
                          seconds=round(time.time()-started, 1), released=False)
        save(data)
        print(name, f'moved {size/2**30:.2f} GiB, {len(first)} entries, RAM copy kept as {ram}')
    elif mode == 'release':
        assert live.is_symlink() and Path(os.readlink(live)) == disk and name in data
        if ram.exists():
            shutil.rmtree(ram)
        data[name]['released'] = time.strftime('%Y-%m-%dT%H:%M:%S')
        save(data)
        print(name, 'RAM copy released')
    else:
        assert live.is_symlink() and ram.is_dir()
        exchange(ram, live)  # live is the RAM directory again, ram holds the symlink
        ram.unlink()
        data.pop(name, None)
        save(data)
        print(name, 'restored to RAM; disk copy kept at', disk)
