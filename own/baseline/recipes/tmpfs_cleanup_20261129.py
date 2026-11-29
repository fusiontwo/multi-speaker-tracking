"""Delete the five tmpfs leftovers of the 11:45 boot that the user approved (message "Execution Continuation & System Maintenance
Approval" §3), and nothing else. Second attempt: the first, inside recipes/gpu_boundary_20261129.sh at 18:16, stopped before any
deletion (a df header parse error in its RAM/tmpfs record). Run it inside both GPU leases, so it happens at a GPU work boundary:

    flock .artifacts/large-gpu.lock flock .artifacts/dicow-second-gpu.lock python3 recipes/tmpfs_cleanup_20261129.py

Checks right before deleting (all must hold, else nothing is deleted): each path is exactly one of the five, a real directory
(not a symlink) directly under /dev/shm, and no process of this user has a file, cwd, root, exe or mapping inside it. The earlier
checks (disk copies against staging/shm-relocated/RELOCATED.json; no reference in projects, configs, environments, manifests,
frozen evidence) are recorded in DAILY_REPORT_20261129.md §0-1. Writes evidence/inputs/tmpfs-leftover-cleanup-20261129.json with
MemAvailable, MemFree, Shmem, swap use and the use of /dev/shm and /run/user/1000 before and after.
"""
import json
import os
from pathlib import Path
import shutil
import time

PATHS = [Path(p) for p in (
    '/dev/shm/.official-rsl2019-5vkzvqnm.partial-boot-restore-20261129-1145',
    '/dev/shm/.official-moss-google-k6sH1j.partial-boot-restore-20261129-1145',
    '/dev/shm/.official-ami-dev-kXnS7L.partial-boot-restore-20261129-1145',
    '/dev/shm/.dixtral-torch210-1000.failed-boot-build-20261129-1145',
    '/dev/shm/.dixtral-torch210-1000-independent.failed-boot-build-20261129-1145')]
base = Path(__file__).resolve().parents[1]


def state():
    mem = {l.split(':')[0]: int(l.split()[1]) for l in Path('/proc/meminfo').read_text().splitlines()}
    used = {}
    for mount in ('/dev/shm', '/run/user/1000'):
        st = os.statvfs(mount)
        used[mount] = (st.f_blocks - st.f_bfree) * st.f_frsize
    return dict(time=time.strftime('%F %T'), MemAvailable_gib=round(mem['MemAvailable'] / 2**20, 3),
                MemFree_gib=round(mem['MemFree'] / 2**20, 3), Shmem_gib=round(mem['Shmem'] / 2**20, 3),
                swap_used_gib=round((mem['SwapTotal'] - mem['SwapFree']) / 2**20, 3), tmpfs_used_bytes=used)


def users():
    hits = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit() or proc.name == str(os.getpid()):
            continue
        try:
            links = [os.readlink(f) for f in (proc/'fd').iterdir()] + [os.readlink(proc/x) for x in ('cwd', 'root', 'exe')]
            maps = (proc/'maps').read_text()
        except OSError:
            continue
        if any(str(p) in t for p in PATHS for t in links) or any(str(p) in maps for p in PATHS):
            hits.append(proc.name)
    return hits


done_record = base/'evidence/inputs/tmpfs-leftover-cleanup-20261129.json'
if done_record.is_file() and json.loads(done_record.read_text()).get('deleted') == [str(p) for p in PATHS]:
    # already done (19:36): never repeat and never overwrite the record of the actual deletion
    print('tmpfs cleanup already done:', json.loads(done_record.read_text())['before']['time'], '- nothing to do, record kept', flush=True)
    raise SystemExit(0)
record = dict(paths=[str(p) for p in PATHS], approval='user message "Execution Continuation & System Maintenance Approval" §3',
              first_attempt='2026-11-29 18:16 inside recipes/gpu_boundary_20261129.sh: stopped before deleting (df parse error)')
record['exists'] = {str(p): p.is_dir() and not p.is_symlink() and p.parent == Path('/dev/shm') for p in PATHS}
record['bytes'] = {str(p): sum(f.stat().st_size for f in p.rglob('*') if f.is_file() and not f.is_symlink()) for p in PATHS if p.is_dir()}
record['process_users'] = users()
record['before'] = state()
deleted = []
if record['process_users'] or not all(record['exists'].values()):
    record['note'] = 'not deleted: a check failed'
else:
    for p in PATHS:  # one exact path at a time, no pattern
        shutil.rmtree(p)
        deleted.append(str(p))
    time.sleep(3)
record['deleted'] = deleted
record['after'] = state()
(base/'evidence/inputs/tmpfs-leftover-cleanup-20261129.json').write_text(json.dumps(record, indent=1) + '\n')
print('tmpfs cleanup: deleted', len(deleted), 'of', len(PATHS), '| before', record['before'], '| after', record['after'], flush=True)
