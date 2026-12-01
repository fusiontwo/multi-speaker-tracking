#!/usr/bin/env python3
"""Compare the installed distributions of an environment with the release's uv.lock (run with that env's python, -I).

Usage: ENV/bin/python -I nemo_env_vs_lock.py UV_LOCK EXTRA OUT.json
Reads importlib.metadata of the running interpreter only (no package import besides stdlib).
"""
import json
import re
import sys
import tomllib
from importlib import metadata


def norm(n):
    return re.sub(r'[-_.]+', '-', n).lower()


lock = tomllib.loads(open(sys.argv[1], 'rb').read().decode())
extra = sys.argv[2]
other = {'cu13': 'cu12', 'cu12': 'cu13'}[extra]
pkgs = {}
for p in lock['package']:
    pkgs.setdefault(norm(p['name']), []).append(p)

installed = {}
for d in metadata.distributions():
    installed[norm(d.metadata['Name'])] = d.version

rows = []
for name, ver in sorted(installed.items()):
    cands = pkgs.get(name)
    if not cands:
        rows.append(dict(name=name, installed=ver, status='NOT_IN_LOCK'))
        continue
    versions = sorted({c.get('version', 'dynamic') for c in cands})
    if ver in versions:
        # if several versions exist, check the matching entry's markers do not exclude our extra
        match = [c for c in cands if c.get('version', 'dynamic') == ver]
        markers = [' | '.join(c.get('resolution-markers', [])) for c in match]
        flag = 'OK'
        if len(versions) > 1:
            txt = ' '.join(markers)
            if f'extra-11-nemo-toolkit-{other}' in txt and f'extra-11-nemo-toolkit-{extra}' not in txt:
                flag = 'OK_VERSION_BUT_MARKER_FOR_OTHER_EXTRA'
        rows.append(dict(name=name, installed=ver, status=flag, lock_versions=versions))
    else:
        rows.append(dict(name=name, installed=ver, status='VERSION_NOT_IN_LOCK', lock_versions=versions))

summary = {}
for r in rows:
    summary[r['status']] = summary.get(r['status'], 0) + 1
out = dict(python=sys.executable, extra=extra, installed=len(installed), summary=summary,
           problems=[r for r in rows if r['status'] != 'OK'], key={n: installed.get(n) for n in (
               'torch', 'triton', 'nemo-toolkit', 'numpy', 'scipy', 'lhotse', 'lightning', 'pytorch-lightning', 'numba-cuda',
               'nvidia-cublas', 'nvidia-cublas-cu12', 'nvidia-cudnn-cu13', 'nvidia-cudnn-cu12', 'omegaconf', 'hydra-core',
               'librosa', 'soundfile', 'transformers')})
open(sys.argv[3], 'w').write(json.dumps(out, indent=1) + '\n')
print(json.dumps(dict(extra=extra, installed=len(installed), summary=summary), indent=None))
for r in out['problems']:
    print('  ', r)
