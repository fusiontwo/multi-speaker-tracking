#!/usr/bin/env python3
"""For two Python environments, count site-packages files (symlinks resolved) that are the SAME physical file (inode)."""
import os, sys, json, collections
from pathlib import Path
def files(sp):
    out = {}
    for dp, dns, fns in os.walk(sp, followlinks=True):
        if '__pycache__' in dp:
            continue
        for fn in fns:
            p = os.path.join(dp, fn)
            try:
                st = os.stat(p)
            except OSError:
                continue
            out[os.path.relpath(p, sp)] = (st.st_dev, st.st_ino, st.st_size)
    return out
res = []
for pair in sys.argv[1:]:
    a, b = pair.split('::')
    fa, fb = files(a), files(b)
    common = set(fa) & set(fb)
    same = [p for p in common if fa[p][:2] == fb[p][:2]]
    by_pkg = collections.Counter(p.split('/')[0] for p in same)
    bytes_same = sum(fa[p][2] for p in same); bytes_all = sum(fa[p][2] for p in common)
    diff_pkgs = collections.Counter(p.split('/')[0] for p in common if fa[p][:2] != fb[p][:2])
    res.append(dict(A=a, B=b, files_A=len(fa), files_B=len(fb), common_paths=len(common), same_inode=len(same),
                    same_inode_bytes_fraction=round(bytes_same/max(bytes_all, 1), 4),
                    top_shared_packages=by_pkg.most_common(12), packages_with_distinct_files=diff_pkgs.most_common(12)))
    print(json.dumps(res[-1]))
