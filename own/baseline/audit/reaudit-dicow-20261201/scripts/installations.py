"""Re-audit 2026-12-01: the two DiCoW installations, read-only. Writes only to argv[1].

1. Each pristine tree (src/ts-asr-pristine-4f100c039dd1 and -b) against the commit's blobs in the release clone src/ts-asr: every
   commit file present with the commit's git blob id; files not in the commit listed (runtime __pycache__ expected).
2. Files of the trees and of the four environments (dicow-official-torch270, -b, diarizen-gpu, diarizen-independent) modified after
   the approval of 2026-11-30 10:09 KST (excluding __pycache__/*.pyc): none expected, so the 8 decodes ran in the same installations
   that the approved conditions ran in.
3. a and b are other files: realpaths differ, no shared inode between the two trees or the two envs' lib folders.
"""
import hashlib
import json
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path
import subprocess
import sys

base = Path(__file__).resolve().parents[3]
root = (base/'.artifacts').resolve()
COMMIT = json.loads((base/'locks/sources.json').read_bytes())['ts-asr']['commit']
APPROVAL = datetime(2026, 11, 30, 10, 9, tzinfo=timezone(timedelta(hours=9))).timestamp()


def blob(path):
    data = Path(path).read_bytes()
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def walk(top):
    for folder, dirs, names in os.walk(top):
        dirs[:] = [d for d in dirs if d != '__pycache__']
        for n in names:
            yield Path(folder)/n


listing = subprocess.check_output(['git', '-C', str(root/'src/ts-asr'), 'ls-tree', '-r', COMMIT], text=True).splitlines()
commit_files = {line.split('\t', 1)[1]: line.split()[2] for line in listing if line.split()[1] == 'blob'}
modes = {line.split('\t', 1)[1]: line.split()[0] for line in listing}
out = {'commit': COMMIT, 'commit_files': len(commit_files), 'trees': {}, 'envs': {}}
inodes = {}
for name in ('src/ts-asr-pristine-4f100c039dd1', 'src/ts-asr-pristine-4f100c039dd1-b'):
    tree = root/name
    differ, missing = [], []
    for rel, oid in commit_files.items():
        p = tree/rel
        if modes[rel] == '120000':
            ok = p.is_symlink() and hashlib.sha1(b'blob %d\0' % len(os.readlink(p).encode()) + os.readlink(p).encode()).hexdigest() == oid
        else:
            ok = p.is_file() and blob(p) == oid
        if not p.exists() and not p.is_symlink():
            missing.append(rel)
        elif not ok:
            differ.append(rel)
    present = {str(p.relative_to(tree)) for p in walk(tree)}
    extra = sorted(present - set(commit_files))
    pyc_dirs = sorted(str(Path(f).relative_to(tree)) for f, _, _ in os.walk(tree) if Path(f).name == '__pycache__')
    newer = sorted(str(p.relative_to(tree)) for p in walk(tree) if p.lstat().st_mtime > APPROVAL)
    inodes[name] = {(p.lstat().st_dev, p.lstat().st_ino) for p in walk(tree) if not p.is_symlink()}
    out['trees'][name] = dict(realpath=os.path.realpath(tree), commit_files_equal=len(commit_files) - len(differ) - len(missing),
                              differing=differ, missing=missing, files_not_in_commit=extra, pycache_dirs=pyc_dirs,
                              modified_after_approval=newer)
    print(name, 'equal', out['trees'][name]['commit_files_equal'], '/', len(commit_files), 'differ', differ, 'missing', missing,
          'extra', extra[:10], 'newer', newer[:10], flush=True)
a, b = inodes.values()
out['trees_shared_inodes'] = len(a & b)
env_inodes = {}
for env in ('dicow-official-torch270', 'dicow-official-torch270-b', 'diarizen-gpu', 'diarizen-independent'):
    top = root/'env'/env
    newer, count = [], 0
    ino = set()
    for p in walk(top):
        if p.suffix == '.pyc':
            continue
        st = p.lstat()
        count += 1
        if st.st_mtime > APPROVAL or st.st_ctime > APPROVAL:
            newer.append(str(p.relative_to(top)))
        if not p.is_symlink() and 'lib' in p.relative_to(top).parts[:1]:
            ino.add((st.st_dev, st.st_ino))
    env_inodes[env] = ino
    cfg = (top/'pyvenv.cfg').read_text() if (top/'pyvenv.cfg').is_file() else None
    out['envs'][env] = dict(realpath=os.path.realpath(top), files=count, modified_or_changed_after_approval=newer[:50],
                            n_modified_or_changed_after_approval=len(newer), pyvenv_cfg=cfg)
    print(env, 'files', count, 'changed after approval', len(newer), newer[:5], flush=True)
out['dicow_envs_shared_inodes'] = len(env_inodes['dicow-official-torch270'] & env_inodes['dicow-official-torch270-b'])
out['diarizen_envs_shared_inodes'] = len(env_inodes['diarizen-gpu'] & env_inodes['diarizen-independent'])
Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + '\n')
print('trees shared inodes', out['trees_shared_inodes'], 'dicow envs shared', out['dicow_envs_shared_inodes'], 'diarizen envs shared', out['diarizen_envs_shared_inodes'])
