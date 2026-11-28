"""Compare installed diarizen and pyannote.audio .py files in each env against git blobs of src/diarizen @ 844f5555."""
import hashlib, subprocess, sys
from pathlib import Path
ROOT = Path('/home/yereum/speech-official-XyMSS1')
REPO = ROOT/'src/diarizen'
COMMIT = '844f5555b0a98acd0931511fc641a8c5b8ba92c7'
tree = subprocess.check_output(['git','-C',str(REPO),'ls-tree','-r',COMMIT]).decode().splitlines()
blobs = {}
for line in tree:
    meta, path = line.split('\t',1)
    mode, typ, sha = meta.split()
    if typ == 'blob':
        blobs[path] = sha
def git_blob_sha(data):
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()
def check(env, site_rel_pkgs):
    sp = next((ROOT/'env'/env/'lib').glob('python*/site-packages'))
    out = {'same':0,'diff':[],'missing_in_git':[]}
    for pkg, git_prefix in site_rel_pkgs:
        base = sp/pkg
        if not base.exists():
            out['diff'].append(f'NOPKG {base}'); continue
        for f in sorted(base.rglob('*.py')):
            rel = f.relative_to(base)
            gp = f'{git_prefix}/{rel}'
            if gp not in blobs:
                out['missing_in_git'].append(gp); continue
            if git_blob_sha(f.read_bytes()) == blobs[gp]:
                out['same'] += 1
            else:
                out['diff'].append(gp)
    # also check git files not installed
    return out
pk = [('diarizen','diarizen'),('pyannote/audio','pyannote-audio/pyannote/audio')]
for env in ['diarizen-gpu','diarizen-independent']:
    r = check(env, pk)
    print(env, 'same', r['same'], 'diff', r['diff'][:20], 'not_in_git', r['missing_in_git'][:20])
# official torch211: editable source tree
src = ROOT/'env/diarizen-official-torch211/source'
same=0; diff=[]; extra=[]
for f in sorted(src.rglob('*.py')):
    rel = str(f.relative_to(src))
    if '/build/' in rel or rel.startswith('build/') or '.egg-info' in rel: continue
    if rel not in blobs:
        extra.append(rel); continue
    if git_blob_sha(f.read_bytes()) == blobs[rel]: same+=1
    else: diff.append(rel)
print('official-torch211 source', 'same', same, 'diff', diff[:20], 'not_in_git', extra[:20])
# git py files under diarizen/ and pyannote-audio/pyannote/audio not present in installed env
sp = next((ROOT/'env/diarizen-gpu/lib').glob('python*/site-packages'))
missing=[p for p in blobs if p.endswith('.py') and (p.startswith('diarizen/') and not (sp/p).exists())]
missing2=[p for p in blobs if p.endswith('.py') and p.startswith('pyannote-audio/pyannote/audio/') and not (sp/p.replace('pyannote-audio/','')).exists()]
print('git .py not installed in diarizen-gpu:', missing[:10], missing2[:10])
