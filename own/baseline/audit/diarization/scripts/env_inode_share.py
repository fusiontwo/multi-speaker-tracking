"""Fraction of files in installation B's site-packages that are the same inode as the corresponding file in A."""
import os, sys, json
from pathlib import Path
E = Path('/home/yereum/speech-official-XyMSS1/env')
res = {}
for a, b in [('community', 'community-independent'), ('diarizen-gpu', 'diarizen-independent'), ('lseend', 'lseend-independent')]:
    sa = next((E / a / 'lib').glob('python3*/site-packages'))
    sb = next((E / b / 'lib').glob('python3*/site-packages'))
    n = same = differ = missing = 0
    nonshared = []
    for root, dirs, files in os.walk(sb):
        for f in files:
            pb = Path(root) / f
            if pb.is_symlink():
                continue
            rel = pb.relative_to(sb)
            pa = sa / rel
            n += 1
            if not pa.exists():
                missing += 1
                continue
            if os.stat(pa).st_ino == os.stat(pb).st_ino:
                same += 1
            else:
                differ += 1
                if len(nonshared) < 15 and not str(rel).endswith(('.pyc', 'RECORD', 'INSTALLER', 'direct_url.json')):
                    nonshared.append(str(rel))
    res[f'{a} vs {b}'] = dict(files_in_B=n, same_inode_as_A=same, different_inode=differ, absent_in_A=missing, examples_not_shared=nonshared)
    print(a, b, res[f'{a} vs {b}'])
Path(sys.argv[1]).write_text(json.dumps(res, indent=1))
