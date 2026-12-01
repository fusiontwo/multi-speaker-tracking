"""Reference provenance for DiariZen AMI, AliMeeting, MSDWild and VoxConverse (NOTSOFAR-1: nsf_reference_check.py).
Usage: python3 -I reference_check.py <artifacts> <audit out dir> <out.json>"""
import hashlib, json, subprocess, sys
from collections import defaultdict
from pathlib import Path
root, out_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sha = lambda b: hashlib.sha256(b).hexdigest()
blob = lambda b: hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest()
dz = root / 'src/diarizen'
DZ = '844f5555b0a98acd0931511fc641a8c5b8ba92c7'
tree = {}
for line in subprocess.check_output(['git', '-C', str(dz), 'ls-tree', '-r', DZ], text=True).splitlines():
    meta, path = line.split('\t', 1); tree[path] = meta.split()[2]
res = {}
def norm(lines):
    rows = []
    for l in lines:
        f = l.split()
        if f and f[0] == 'SPEAKER':
            rows.append((f[1], round(float(f[3]), 4), round(float(f[4]), 4), f[7]))
    return sorted(rows)
# AMI and AliMeeting: the files DiariZen releases at the pinned commit
for corpus in ('AMI', 'AliMeeting'):
    rel = f'recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/{corpus}/rttm'
    data = (dz / rel).read_bytes()
    lines = data.decode().splitlines()
    wav = [l.split()[0] for l in (dz / rel).with_name('wav.scp').read_text().splitlines()]
    uris = sorted({l.split()[1] for l in lines if l.startswith('SPEAKER')})
    r = dict(path=str(dz / rel), sha256=sha(data), git_blob=blob(data), blob_at_commit=tree.get(rel), identical_to_commit_blob=blob(data) == tree.get(rel),
             lines=len(lines), speaker_lines=sum(l.startswith('SPEAKER') for l in lines), recordings=len(uris), equals_wav_scp=sorted(wav) == uris,
             speech_seconds=round(sum(float(l.split()[4]) for l in lines if l.startswith('SPEAKER')), 3))
    if corpus == 'AMI':
        roster = sorted((root / 'src/pyami/lists/test.meetings.txt').read_text().split())
        pyami = []
        for u in roster:
            pyami += (root / 'src/pyami/only_words/rttms/test' / (u + '.rttm')).read_text().splitlines()
        r.update(pyami_test_list_equal=roster == uris, pyami_only_words_same_turns=norm(lines) == norm(pyami),
                 pyami_commit=subprocess.check_output(['git', '-C', str(root / 'src/pyami'), 'rev-parse', 'HEAD'], text=True).strip())
    res[corpus] = r
# MSDWild few.val: official file fetched at the locked revision (out/msdwild/few.val.rttm), regrouped as tools/prepare_diarization_sets.py does
off = (out_dir / 'msdwild/few.val.rttm').read_bytes()
mtree = {x['path']: x['sha'] for x in json.loads((out_dir / 'msdwild/tree.json').read_text())['tree'] if x['type'] == 'blob'}
grouped = defaultdict(list)
for line in off.decode().splitlines():
    grouped[line.split()[1]].append(line)
derived = ''.join('\n'.join(lines) + '\n' for uid, lines in sorted(grouped.items())).encode()
used = (root / 'data/diarization-benchmarks/msdwild/rttm').read_bytes()
res['MSDWild'] = dict(official_sha256=sha(off), official_git_blob=blob(off), blob_in_tree=mtree.get('rttms/few.val.rttm'),
                      official_equals_tree_blob=blob(off) == mtree.get('rttms/few.val.rttm'), official_has_crlf=b'\r' in off,
                      official_lines=len(off.decode().splitlines()), recordings=len(grouped), used_path=str(root / 'data/diarization-benchmarks/msdwild/rttm'),
                      used_sha256=sha(used), rederived_sha256=sha(derived), used_equals_rederivation=used == derived,
                      used_identical_to_official=used == off, same_line_multiset=sorted(off.decode().splitlines()) == sorted(used.decode().splitlines()),
                      manifest_uids_equal=sorted(r['uid'] for r in json.loads((root / 'data/diarization-benchmarks/msdwild/manifest.json').read_text())) == sorted(grouped))
# VoxConverse v0.3 test: per-file refs vs the upstream tree at 24bf60be, then the reference.txt derivation of recipes/diarizen_vox_score.py
vtree = {x['path']: x['sha'] for x in json.loads((out_dir / 'voxconverse/tree.json').read_text())['tree'] if x['type'] == 'blob'}
rows = json.loads((root / 'data/voxconverse/manifest.json').read_text())
bad, pieces = [], []
for row in rows:
    data = (root / 'data/voxconverse/refs' / (row['uid'] + '.rttm')).read_bytes()
    if blob(data) != vtree.get(f"test/{row['uid']}.rttm") or sha(data) != row['reference_sha256']:
        bad.append(row['uid'])
    pieces += [raw for raw in data.splitlines() if raw.strip()]
vref = b'\n'.join(pieces) + b'\n'
test_files = sorted(p[5:-5] for p in vtree if p.startswith('test/') and p.endswith('.rttm'))
existing = {}
for p in sorted((root / 'outputs').glob('*/reference.txt')):
    if 'diarizen' in p.parent.name and 'vox' in p.parent.name:
        b = p.read_bytes(); existing[str(p)] = dict(sha256=sha(b), equals_derivation=b == vref)
res['VoxConverse'] = dict(upstream_test_files=len(test_files), manifest_rows=len(rows), manifest_equals_upstream_test=sorted(r['uid'] for r in rows) == test_files,
                          per_file_mismatch=bad, derived_sha256=sha(vref), derived_lines=len(pieces), existing_reference_txt=existing)
json.dump(res, open(out, 'w'), indent=1)
for k, v in res.items():
    print(k, json.dumps(v)[:900])
