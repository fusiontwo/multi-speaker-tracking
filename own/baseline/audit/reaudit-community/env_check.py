"""For env A and B: installed dists vs locks/environments/*.txt; every RECORD sha256; pyannote/audio files vs git blobs of a1ed3bb; inode sharing."""
import base64, csv, hashlib, json, os, re, subprocess, sys
from pathlib import Path
BASE = Path(sys.argv[1]); out = Path(sys.argv[2])
ROOT = (BASE/'.artifacts').resolve()
SRC = ROOT/'src/community'; COMMIT = 'a1ed3bb0440d33d18622e1cb6b138431cfaf4f7a'
tree = {}
for line in subprocess.check_output(['git','-C',str(SRC),'ls-tree','-r',COMMIT,'src/pyannote/audio']).decode().splitlines():
    meta, path = line.split('\t'); mode, typ, blob = meta.split()
    tree[path[len('src/pyannote/audio/'):]] = blob
def norm(n): return re.sub(r'[-_.]+','-',n).lower()
def blobsha(p):
    d = p.read_bytes(); return hashlib.sha1(b'blob %d\0' % len(d) + d).hexdigest()
res = {}
inodes = {}
for side, env, lockname in (('A','community','community.txt'),('B','community-independent','community-independent.txt')):
    sp = ROOT/'env'/env/'lib/python3.12/site-packages'
    lock = {norm(l.split('==')[0]): l.split('==')[1].strip() for l in (BASE/'locks/environments'/lockname).read_text().splitlines() if '==' in l and not l.startswith('#')}
    installed = {}
    bad, checked, missing = [], 0, []
    ino = {}
    for di in sorted(sp.glob('*.dist-info')):
        meta = (di/'METADATA').read_text(errors='replace')
        name = re.search(r'^Name: (.+)$', meta, re.M).group(1).strip(); ver = re.search(r'^Version: (.+)$', meta, re.M).group(1).strip()
        installed[norm(name)] = ver
        for row in csv.reader((di/'RECORD').read_text().splitlines()):
            if not row or not row[1]: continue
            f = (sp/row[0]).resolve() if not row[0].startswith('..') else (sp/row[0]).resolve()
            if not f.exists(): missing.append(row[0]); continue
            algo, digest = row[1].split('=', 1)
            h = hashlib.new(algo)
            with open(f, 'rb') as s:
                for chunk in iter(lambda: s.read(1 << 20), b''): h.update(chunk)
            checked += 1
            if base64.urlsafe_b64encode(h.digest()).rstrip(b'=').decode() != digest: bad.append(row[0])
            st = f.stat(); ino[row[0]] = (st.st_dev, st.st_ino)
    inodes[side] = ino
    pa = sp/'pyannote/audio'
    pyfiles = {str(p.relative_to(pa)): p for p in pa.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    src_mismatch = [k for k, b in tree.items() if k not in pyfiles or blobsha(pyfiles[k]) != b]
    extra = sorted(k for k in pyfiles if k not in tree)
    res[side] = dict(site_packages=str(sp), dists=len(installed),
        lock_equal=installed == lock, lock_diff={k: (installed.get(k), lock.get(k)) for k in set(installed) | set(lock) if installed.get(k) != lock.get(k)},
        record_files_checked=checked, record_mismatches=bad, record_missing=missing[:50], record_missing_count=len(missing),
        pyannote_audio_files_in_commit=len(tree), pyannote_audio_mismatch_vs_commit=src_mismatch, pyannote_audio_extra_files=extra)
common = set(inodes['A']) & set(inodes['B'])
shared = [k for k in common if inodes['A'][k] == inodes['B'][k]]
res['inode_sharing'] = dict(common_record_paths=len(common), same_inode=len(shared),
    pyannote_shared=[k for k in shared if k.startswith('pyannote')][:40])
out.write_text(json.dumps(res, indent=1) + '\n')
for s in ('A','B'):
    r = res[s]; print(s, r['dists'], 'lock_equal', r['lock_equal'], 'checked', r['record_files_checked'], 'bad', len(r['record_mismatches']), 'missing', r['record_missing_count'], 'src_mismatch', r['pyannote_audio_mismatch_vs_commit'], 'extra', r['pyannote_audio_extra_files'][:10])
print('inodes', res['inode_sharing']['common_record_paths'], res['inode_sharing']['same_inode'], res['inode_sharing']['pyannote_shared'][:10])
