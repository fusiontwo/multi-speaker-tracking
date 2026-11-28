import hashlib, subprocess, sys
from pathlib import Path
repo, commit, tree, prefix = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
lines = subprocess.check_output(['git','-C',repo,'ls-tree','-r',commit,prefix]).decode().splitlines()
blobs = {l.split('\t',1)[1]: l.split()[2] for l in lines}
def gs(b): return hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest()
same=diff=0; missing=[]; d=[]
for path, sha in blobs.items():
    f = tree/path
    if not f.exists(): missing.append(path); continue
    if gs(f.read_bytes()) == sha: same+=1
    else: diff+=1; d.append(path)
extra=[str(p.relative_to(tree)) for p in tree.rglob('*') if p.is_file() and str(p.relative_to(tree)) not in blobs and '__pycache__' not in str(p)]
print('tracked', len(blobs), 'same', same, 'diff', diff, d[:5], 'missing', missing[:5], 'extra(non-pycache)', extra[:10])
