"""Shared inodes / symlinks between the two Nemotron envs (read-only)."""
import json, os, sys
from collections import Counter
from pathlib import Path
envs = {s: Path(f'/home/yereum/speech-official-XyMSS1/env/nemotron-official-{s}') for s in ('cu13', 'cu12')}
inodes, links, nlink_gt1, sizes = {}, {}, {}, {}
for s, e in envs.items():
    ino = {}
    syml = []
    multi = 0
    for root, dirs, files in os.walk(e):
        for f in files + [d for d in dirs if os.path.islink(os.path.join(root, d))]:
            p = os.path.join(root, f)
            st = os.lstat(p)
            if os.path.islink(p):
                syml.append((os.path.relpath(p, e), os.readlink(p)))
                continue
            ino[(st.st_dev, st.st_ino)] = os.path.relpath(p, e)
            if st.st_nlink > 1:
                multi += 1
    inodes[s] = ino
    links[s] = syml
    nlink_gt1[s] = multi
shared = set(inodes['cu13']) & set(inodes['cu12'])
shared_paths = sorted(inodes['cu13'][k] for k in shared)
top = Counter(p.split('/')[3] if p.startswith('lib/python3.13/site-packages/') and len(p.split('/')) > 3 else p.split('/')[0] for p in shared_paths)
# symlinks that point outside the env
out = {s: [(a, b) for a, b in links[s] if os.path.isabs(b) and not b.startswith(str(envs[s]))] for s in envs}
rep = dict(files=dict((s, len(inodes[s])) for s in envs), files_with_nlink_gt1=nlink_gt1, shared_inodes_between_envs=len(shared),
           shared_by_top_package=top.most_common(40), symlinks=dict((s, len(links[s])) for s in envs),
           symlinks_pointing_outside_env=dict((s, out[s][:30]) for s in envs),
           nemo_files_shared=sum(1 for p in shared_paths if '/site-packages/nemo/' in p),
           torch_files_shared=sum(1 for p in shared_paths if '/site-packages/torch/' in p))
# torch version / nvidia libs per env
for s, e in envs.items():
    sp = e / 'lib/python3.13/site-packages'
    rep[f'{s}_torch_dist'] = sorted(p.name for p in sp.glob('torch-*.dist-info'))
    rep[f'{s}_nvidia_dists'] = sorted(p.name for p in sp.glob('nvidia_*.dist-info'))[:40]
    rep[f'{s}_sitecustomize'] = [str(p) for p in sp.glob('*customize*.py')]
    rep[f'{s}_pth'] = sorted(p.name for p in sp.glob('*.pth'))
print(json.dumps(rep, indent=1))
