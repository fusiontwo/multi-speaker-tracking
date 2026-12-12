"""SPATEX Strict attempt 2026-12-01: read-only independence and content check of installation B (env/spatex-gpu-b)
against installation A (env/spatex-gpu). Shared inodes (any file of B that is the same inode as a file of A) must be 0.
Usage: python3 recipes/spatex_strict_20261201_env_check.py OUT_JSON
"""
import hashlib
import json
import os
from pathlib import Path
import sys

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
A, B = root / 'env/spatex-gpu', root / 'env/spatex-gpu-b'


def walk(top):
    entries = {}
    for directory, dirs, files in os.walk(top):
        for name in files:
            path = Path(directory) / name
            info = os.lstat(path)
            entries[str(path.relative_to(top))] = (path, info)
    return entries


def sha(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 22), b''):
            digest.update(block)
    return digest.hexdigest()


a, b = walk(A), walk(B)
regular = lambda e: {k: v for k, v in e.items() if not os.path.islink(v[0])}
ra, rb = regular(a), regular(b)
inodes_a = {(i.st_dev, i.st_ino) for _, i in ra.values()}
shared = sorted(k for k, (_, i) in rb.items() if (i.st_dev, i.st_ino) in inodes_a)
multi_link_b = sorted(k for k, (_, i) in rb.items() if i.st_nlink > 1)
skip = lambda k: '__pycache__' in k.split('/')
common = sorted(k for k in ra.keys() & rb.keys() if not skip(k))
differ = [k for k in common if ra[k][1].st_size != rb[k][1].st_size or sha(ra[k][0]) != sha(rb[k][0])]
only_a = sorted(k for k in ra.keys() - rb.keys() if not skip(k))
only_b = sorted(k for k in rb.keys() - ra.keys() if not skip(k))
links_b = {k: os.readlink(v[0]) for k, v in b.items() if os.path.islink(v[0])}
links_a = {k: os.readlink(v[0]) for k, v in a.items() if os.path.islink(v[0])}
result = dict(
    environment_a=str(A), environment_b=str(B),
    regular_files=dict(a=len(ra), b=len(rb)),
    shared_inodes_b_with_a=len(shared), shared_inode_paths=shared[:50],
    b_files_with_more_than_one_link=len(multi_link_b), b_multi_link_paths=multi_link_b[:50],
    common_files_compared=len(common), common_files_with_different_bytes=differ,
    only_in_a_excluding_pycache=only_a, only_in_b_excluding_pycache=only_b,
    symlinks_a=links_a, symlinks_b=links_b,
    pyvenv_cfg_a=(A / 'pyvenv.cfg').read_text(), pyvenv_cfg_b=(B / 'pyvenv.cfg').read_text())
Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: v for k, v in result.items() if k not in ('symlinks_a', 'symlinks_b', 'only_in_a_excluding_pycache')}, indent=1)[:3000])
print('only_in_a (non-pycache):', len(only_a))
