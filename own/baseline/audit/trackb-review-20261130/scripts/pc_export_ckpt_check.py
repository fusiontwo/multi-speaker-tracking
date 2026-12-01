"""Reviewer: pristine export vs commit 7db2e47c (git cat-file, independent of the runner's blob-hash code), checkpoint copy
vs the released files, the loader fingerprint vs the earlier equivalence record. Read only."""
import hashlib, json, os, subprocess, sys
from pathlib import Path
ART = Path('/home/yereum/speech-official-XyMSS1')
REPO, PRI = ART / 'src/phasecoder', ART / 'src/phasecoder-pristine-7db2e47c'
OUT = ART / 'outputs/phasecoder-trackb-20261130'
PKG = Path('/home/yereum/proj/multi-speaker/own/baseline')
C = '7db2e47c4653041d5a526236f6f61e44debf3efa'
git = lambda *a: subprocess.run(['git', '--no-optional-locks', '-C', str(REPO), *a], check=True, capture_output=True).stdout
sha = lambda b: hashlib.sha256(b).hexdigest()
res = {}
full = git('rev-parse', C + '^{commit}').decode().strip()
tree = [l.split('\t', 1) for l in git('ls-tree', '-r', '-z', '--full-tree', C).decode().split('\0') if l]
mism, entries = [], []
for meta, path in tree:
    mode, kind, obj = meta.split()
    content = git('cat-file', 'blob', obj)
    local = PRI / path
    ok = local.is_file() and not local.is_symlink() and local.read_bytes() == content
    if mode == '100755':
        ok = ok and os.access(local, os.X_OK)
    entries.append(dict(path=path, mode=mode, ok=ok))
    if not ok:
        mism.append(path)
present = sorted(str(p.relative_to(PRI)) for p in PRI.rglob('*') if p.is_file() or p.is_symlink())
dirs_extra = sorted(str(p.relative_to(PRI)) for p in PRI.rglob('*') if p.is_dir() and not any(e['path'].startswith(str(p.relative_to(PRI)) + '/') for e in entries))
res['export'] = dict(commit=full, blobs=len(tree), files_present=len(present), mismatches=mism,
                     extra_files=sorted(set(present) - {p for _, p in tree}), empty_or_extra_dirs=dirs_extra,
                     model_sha256=sha((PRI / 'phasecoder_jax/phasecoder_model.py').read_bytes()),
                     loader_sha256=sha((PRI / 'phasecoder_jax/checkpoint_utils.py').read_bytes()))
# checkpoint copy
ck = OUT / 'checkpoint-v1-with-metadata'
rel = lambda root: sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file())
released = {p: dict(blob=o) for (m, p) in [(x[0], x[1]) for x in tree] for o in [m.split()[2]] if p.startswith('checkpoints/v1/')}
copy_files = rel(ck)
rows, bad = [], []
for p, d in released.items():
    name = p.removeprefix('checkpoints/v1/')
    blob = git('cat-file', 'blob', d['blob'])
    same = (ck / name).is_file() and (ck / name).read_bytes() == blob
    rows.append(dict(file=name, sha256=sha(blob), copy_equal=same))
    if not same:
        bad.append(name)
extra = sorted(set(copy_files) - {p.removeprefix('checkpoints/v1/') for p in released})
res['checkpoint_copy'] = dict(released_files=len(released), copy_files=len(copy_files), not_equal=bad, extra=extra,
                              metadata_sha256=sha((ck / '_METADATA').read_bytes()) if (ck / '_METADATA').exists() else None)
# loader fingerprint vs equivalence record
eq = json.loads((PKG / 'evidence/inputs/phasecoder-official-loader-equivalence.json').read_text())
res['equivalence_record_keys'] = list(eq.keys())
def norm(n):
    return n.replace("']['", '.').replace("['", '').replace("']", '').replace('.value', '').strip('.')
for lab in 'AB':
    lc = json.loads((OUT / lab / 'loader-check.json').read_text())
    fp = {norm(r['name']): (r['dtype'], tuple(r['shape']), r['sha256']) for r in lc['tensors_fingerprint']}
    res[f'loader_{lab}'] = dict(tensors=len(fp), digest=lc['state_digest'], values=lc['values'])
    res[f'_fp_{lab}'] = fp
print(json.dumps({k: v for k, v in res.items() if not k.startswith('_fp')}, indent=1))
json.dump({k: v for k, v in res.items() if not k.startswith('_fp')}, open(sys.argv[1], 'w'), indent=1)
# dump equivalence structure for inspection
def walk(o, pre='', depth=0):
    if depth > 2: return
    if isinstance(o, dict):
        for k, v in list(o.items())[:12]:
            print(pre + str(k), type(v).__name__, (len(v) if hasattr(v, '__len__') else v) if not isinstance(v, (int, float)) else v)
            walk(v, pre + '  ', depth + 1)
    elif isinstance(o, list) and o:
        print(pre + '[0]', json.dumps(o[0])[:300])
walk(eq)
