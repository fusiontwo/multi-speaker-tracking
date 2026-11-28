#!/usr/bin/env python3
"""Compare a plain directory against a git commit tree by git blob hashes (read-only)."""
import hashlib, os, subprocess, sys, json
repo, commit, root = sys.argv[1], sys.argv[2], sys.argv[3]
out = subprocess.run(['git', '--no-optional-locks', '-C', repo, 'ls-tree', '-r', '-z', commit],
                     capture_output=True, check=True).stdout.decode()
tree = {}
for ent in out.split('\0'):
    if not ent:
        continue
    meta, path = ent.split('\t', 1)
    mode, typ, sha = meta.split()
    if typ == 'blob':
        tree[path] = (mode, sha)
local = {}
for dp, dns, fns in os.walk(root):
    dns[:] = [d for d in dns if d != '__pycache__' and d != '.git']
    for fn in fns:
        p = os.path.join(dp, fn)
        rel = os.path.relpath(p, root)
        if os.path.islink(p):
            data = os.readlink(p).encode()
        else:
            data = open(p, 'rb').read()
        h = hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
        local[rel] = h
missing = sorted(set(tree) - set(local))
extra = sorted(set(local) - set(tree))
diff = sorted(p for p in set(tree) & set(local) if tree[p][1] != local[p])
print(json.dumps({'repo': repo, 'commit': commit, 'root': root, 'tree_files': len(tree),
                  'local_files': len(local), 'missing_in_local': missing, 'extra_in_local': extra,
                  'content_differs': diff}, indent=1))
