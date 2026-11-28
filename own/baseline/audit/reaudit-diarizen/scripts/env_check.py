"""Environments A/B of DiariZen: (1) installed distributions vs the lock file; (2) every file listed in every RECORD
matches its recorded sha256; (3) the installed diarizen and pyannote.audio files equal the pinned DiariZen checkout;
(4) inodes shared between A and B; (5) customisation hooks (sitecustomize/usercustomize, .pth).
Usage: python3 -I env_check.py <artifacts root> <baseline dir> <out.json>"""
import base64, csv, hashlib, json, os, subprocess, sys
from pathlib import Path
root, base, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
src = root / 'src/diarizen'
PROBE = ('import importlib.metadata as m, json, sys; print(json.dumps(dict(exe=sys.executable, prefix=sys.prefix, path=sys.path, '
         'dists=sorted({(d.metadata["Name"].lower().replace("_", "-"), d.version) for d in m.distributions()}))))')
def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h
result = {}
inodes = {}
for env in ('diarizen-gpu', 'diarizen-independent'):
    py = root / 'env' / env / 'bin/python'
    probe = json.loads(subprocess.check_output([str(py), '-I', '-c', PROBE], text=True, env={'PATH': '/usr/bin:/bin'}))
    lock = {tuple(l.lower().replace('_', '-').split('==', 1)) for l in (base / 'locks/environments' / (env + '.txt')).read_text().splitlines()
            if '==' in l and not l.startswith('#')}
    installed = {tuple(x) for x in probe['dists']}
    sp = Path(next(p for p in probe['path'] if p.endswith('site-packages')))
    rec = dict(python=probe['exe'], python_resolved=str(Path(probe['exe']).resolve()), sys_path=probe['path'],
               lock_entries=len(lock), installed=len(installed), only_lock=sorted(lock - installed), only_installed=sorted(installed - lock))
    bad, n, missing = [], 0, []
    ino = {}
    for distinfo in sorted(sp.glob('*.dist-info')):
        record = distinfo / 'RECORD'
        if not record.is_file():
            missing.append(distinfo.name); continue
        for row in csv.reader(record.read_text().splitlines()):
            if not row or not row[0]:
                continue
            path = (sp / row[0]).resolve() if not os.path.isabs(row[0]) else Path(row[0])
            if len(row) < 2 or not row[1]:
                continue
            algo, _, digest = row[1].partition('=')
            n += 1
            if not path.is_file():
                bad.append([str(row[0]), 'missing']); continue
            got = base64.urlsafe_b64encode(sha256(path).digest()).rstrip(b'=').decode()
            if algo != 'sha256' or got != digest:
                bad.append([str(row[0]), 'hash differs'])
            st = path.stat()
            ino[str(path.relative_to(sp)) if str(path).startswith(str(sp)) else str(path)] = (st.st_dev, st.st_ino)
    rec.update(record_files=n, record_mismatches=bad, dists_without_record=missing)
    # installed diarizen / pyannote.audio vs the checkout
    pairs = [(sp / 'diarizen', src / 'diarizen'), (sp / 'pyannote/audio', src / 'pyannote-audio/pyannote/audio')]
    cmp = []
    for inst, orig in pairs:
        files = [p for p in inst.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
        origs = [p for p in orig.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
        diff = [str(p.relative_to(inst)) for p in files if not (orig / p.relative_to(inst)).is_file()
                or sha256(p).digest() != sha256(orig / p.relative_to(inst)).digest()]
        not_installed = sorted(str(p.relative_to(orig)) for p in origs if not (inst / p.relative_to(orig)).exists())
        cmp.append(dict(installed=str(inst), source=str(orig), files=len(files), differing=diff, source_files_not_installed=not_installed))
    rec['installed_vs_checkout'] = cmp
    hooks = [str(p) for p in sp.glob('*.pth')] + [str(p) for d in probe['path'] if d and Path(d).is_dir() for p in Path(d).glob('*customize.py')]
    rec['startup_hooks'] = hooks
    result[env] = rec
    inodes[env] = ino
shared = sorted(k for k in inodes['diarizen-gpu'] if k in inodes['diarizen-independent'] and inodes['diarizen-gpu'][k] == inodes['diarizen-independent'][k])
common = sorted(set(inodes['diarizen-gpu']) & set(inodes['diarizen-independent']))
result['shared_inodes'] = dict(common_paths=len(common), same_inode=len(shared),
                               same_inode_diarizen_or_pyannote_audio=[k for k in shared if k.startswith(('diarizen/', 'pyannote/audio/'))][:50],
                               same_inode_torch=len([k for k in shared if k.startswith('torch/')]), examples=shared[:20])
json.dump(result, open(out, 'w'), indent=1)
for env in ('diarizen-gpu', 'diarizen-independent'):
    r = result[env]
    print(env, r['python_resolved'], 'lock==installed', not r['only_lock'] and not r['only_installed'], r['only_lock'][:3], r['only_installed'][:3],
          'RECORD files', r['record_files'], 'mismatch', len(r['record_mismatches']), r['record_mismatches'][:5], 'no RECORD', r['dists_without_record'],
          [(c['files'], len(c['differing']), c['differing'][:5], c['source_files_not_installed'][:8]) for c in r['installed_vs_checkout']])
print('shared', {k: v for k, v in result['shared_inodes'].items() if k != 'examples'})
