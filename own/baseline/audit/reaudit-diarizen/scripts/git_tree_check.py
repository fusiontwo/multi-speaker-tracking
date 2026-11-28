"""Compare every tracked file of a git checkout with the blob of the given commit (content hash, symlink target, mode).
Usage: python -I git_tree_check.py <repo> <commit> <out.json>"""
import hashlib, json, os, subprocess, sys
repo, commit, out = sys.argv[1:4]
tree = subprocess.check_output(['git', '-C', repo, 'ls-tree', '-r', '-z', commit]).decode().split('\0')
result = dict(repo=repo, commit=commit, head=subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip(),
              files=0, mismatches=[], submodules=[])
for entry in filter(None, tree):
    meta, path = entry.split('\t', 1)
    mode, kind, obj = meta.split()
    full = os.path.join(repo, path)
    if kind == 'commit':
        sub = subprocess.run(['git', '-C', full, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        result['submodules'].append(dict(path=path, pinned=obj, checked_out=sub, equal=sub == obj))
        continue
    result['files'] += 1
    if mode == '120000':
        data = os.readlink(full).encode() if os.path.islink(full) else None
    else:
        data = open(full, 'rb').read() if os.path.isfile(full) and not os.path.islink(full) else None
    if data is None:
        result['mismatches'].append(dict(path=path, problem='missing or wrong type'))
        continue
    h = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
    if h != obj:
        result['mismatches'].append(dict(path=path, problem='content differs', expected=obj, found=h))
    elif mode == '100755' and not os.access(full, os.X_OK):
        result['mismatches'].append(dict(path=path, problem='mode'))
untracked = subprocess.check_output(['git', '-C', repo, 'status', '--porcelain', '--untracked-files=all'], text=True).splitlines()
result['untracked_or_changed_status'] = untracked
json.dump(result, open(out, 'w'), indent=1)
print(result['head'], 'files', result['files'], 'mismatches', len(result['mismatches']), 'submodules', result['submodules'], 'status', untracked[:10])
