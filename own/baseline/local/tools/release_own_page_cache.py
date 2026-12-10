"""Release the clean page cache of this project's own files (PROTOCOL.md, registered 2026-11-29 12:10: Nemotron allocator smoke
test after the reboot). User level only: posix_fadvise(POSIX_FADV_DONTNEED) on every regular file under the project's artifact
root (.artifacts, following its symlinked data folders). The kernel drops only clean, unmapped pages of those files; dirty pages
are written back first, never discarded, so no data can be lost. No system setting, no other user's or project's file, no swap
and no RAM-backed (tmpfs) file is touched; files changed in the last 10 minutes (possibly still being written) are skipped.

    python3 tools/release_own_page_cache.py [--dry-run] [--json OUT]

Prints and optionally writes /proc/meminfo before and after (MemFree, MemAvailable, Cached, SwapFree) and the file count.
"""
import argparse
import json
import os
from pathlib import Path
import time

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--dry-run', action='store_true')
parser.add_argument('--json', type=Path)
args = parser.parse_args()


def meminfo():
    out = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        if key in ('MemFree', 'MemAvailable', 'Cached', 'SwapFree', 'SwapTotal', 'Shmem', 'Dirty'):
            out[key + '_gib'] = round(int(value.split()[0]) / 2**20, 3)
    return out


tmpfs = set()
for line in Path('/proc/mounts').read_text().splitlines():
    fields = line.split()
    if len(fields) > 2 and fields[2] in ('tmpfs', 'ramfs'):
        try:
            tmpfs.add(os.stat(fields[1]).st_dev)
        except OSError:
            pass
before, began, recent = meminfo(), time.time(), time.time() - 600
seen, files, skipped, errors = set(), 0, 0, 0
stack = [root]
while stack:
    folder = stack.pop()
    try:
        real = folder.resolve()
        st = os.stat(real)
    except OSError:
        errors += 1
        continue
    if (st.st_dev, st.st_ino) in seen or st.st_dev in tmpfs:
        continue
    seen.add((st.st_dev, st.st_ino))
    try:
        entries = list(os.scandir(real))
    except OSError:
        errors += 1
        continue
    for entry in entries:
        try:
            if entry.is_dir(follow_symlinks=True):
                stack.append(Path(entry.path))
                continue
            if not entry.is_file(follow_symlinks=True):
                continue
            fst = entry.stat(follow_symlinks=True)
            if fst.st_dev in tmpfs or fst.st_mtime > recent or fst.st_size == 0 or (fst.st_dev, fst.st_ino) in seen:
                skipped += 1
                continue
            seen.add((fst.st_dev, fst.st_ino))
            files += 1
            if not args.dry_run:
                fd = os.open(entry.path, os.O_RDONLY | os.O_NOFOLLOW if not entry.is_symlink() else os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
        except OSError:
            errors += 1
result = dict(root=str(root), dry_run=args.dry_run, files=files, skipped=skipped, errors=errors, wall_s=round(time.time() - began, 1),
              before=before, after=meminfo(), finished=time.strftime('%Y-%m-%d %H:%M:%S'))
print(json.dumps(result), flush=True)
if args.json:
    args.json.write_text(json.dumps(result, indent=1) + '\n')
