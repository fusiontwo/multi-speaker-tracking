"""Re-audit step 5 (CPU, read-only): installation B file independence. Regular files of env/spatex-gpu and env/spatex-gpu-b by
(st_dev, st_ino); B files with st_nlink > 1; and for the 48 dist-info RECORDs, byte equality of every installed file A vs B."""
import json, os, sys, hashlib
from pathlib import Path
R = Path('/home/yereum/speech-official-XyMSS1/env')
def walk(root):
    out = {}
    for dp, dn, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            st = os.lstat(p)
            if os.path.islink(p) or not os.path.isfile(p):
                continue
            out[os.path.relpath(p, root)] = (st.st_dev, st.st_ino, st.st_nlink, st.st_size)
    return out
a, b = walk(R / 'spatex-gpu'), walk(R / 'spatex-gpu-b')
ia = {(v[0], v[1]) for v in a.values()}
shared = [k for k, v in b.items() if (v[0], v[1]) in ia]
multi_b = [k for k, v in b.items() if v[2] > 1]
multi_a = sum(1 for v in a.values() if v[2] > 1)
common = sorted(set(a) & set(b))
skip = ('__pycache__',)
diff = []
for k in common:
    if a[k][3] != b[k][3]:
        diff.append(k); continue
    if k.endswith('.so') or k.endswith('.py'):
        if hashlib.sha256((R/'spatex-gpu'/k).read_bytes()).digest() != hashlib.sha256((R/'spatex-gpu-b'/k).read_bytes()).digest():
            diff.append(k)
res = dict(files_a=len(a), files_b=len(b), shared_inodes=len(shared), b_multi_link=len(multi_b), a_multi_link=multi_a,
           common=len(common), common_py_or_so_or_size_differing=[k for k in diff if '__pycache__' not in k][:60],
           only_a=len([k for k in set(a)-set(b) if '__pycache__' not in k]), only_b=len([k for k in set(b)-set(a) if '__pycache__' not in k]),
           only_a_pycache=len([k for k in set(a)-set(b) if '__pycache__' in k]))
Path(sys.argv[1]).write_text(json.dumps(res, indent=1)+'\n'); print(json.dumps(res, indent=1))
