"""Reference/UEM provenance for the six conditions, from the files the runs actually scored (protocol/truth links of the
A and B folders) against upstream objects:
  AMI       : pyannote/AMI-diarization-setup @67c2d53 only_words test RTTM + UEM (git blob ids of the local clone, clean)
              and the identical BUTSpeechFIT clone; the run's test.uem must equal the concatenated official UEMs.
  AISHELL-4 : HF AISHELL/AISHELL-4 @aada727 test/TextGrid/*.rttm blob ids (hf_aishell4_tree.json, fetched read-only).
  VoxConverse: joonson/voxconverse @24bf60be test/*.rttm blob ids (gh_voxconverse_tree.json, fetched read-only).
  AliMeeting: DiariZen recipe RTTM (third-party conversion) - blob id against the DiariZen clone, per-meeting split.
  AVA-AVD   : fixed-window RTTM versus the local *.original.rttm (absolute video time) shifted by the excerpt offset.
Run: <env/community python> -I reference_provenance.py <repo> <out.json>
"""
import hashlib, json, subprocess, sys
from pathlib import Path

BASE = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2]); ROOT = (BASE / '.artifacts').resolve(); O = ROOT / 'outputs'; HERE = Path(__file__).resolve().parent


def blob(p):
    d = Path(p).read_bytes(); return hashlib.sha1(b'blob %d\0' % len(d) + d).hexdigest()


def git_tree(repo, commit, prefix):
    out = {}
    for line in subprocess.check_output(['git', '-C', str(repo), 'ls-tree', '-r', commit, prefix]).decode().splitlines():
        meta, path = line.split('\t'); out[path] = meta.split()[2]
    return out


def truths(run):
    prot = O / run / 'protocol'
    return {p.stem: p for p in (prot / 'truth').glob('*.rttm')}, prot


res = {}
# AMI
pyami = ROOT / 'src/pyami'; head = subprocess.check_output(['git', '-C', str(pyami), 'rev-parse', 'HEAD']).decode().strip()
tree = git_tree(pyami, head, 'only_words/rttms/test') | git_tree(pyami, head, 'uems/test')
assume = subprocess.check_output(['git', '-C', str(pyami), 'ls-files', '-v']).decode().split('\n')
for run in ('community-benchmark-sdm', 'community-benchmark-independent-sdm', 'community-benchmark-ihm', 'community-benchmark-independent-ihm'):
    t, prot = truths(run)
    ok = {u: blob(p) == tree[f'only_words/rttms/test/{u}.rttm'] for u, p in t.items()}
    uem_expected = ''.join((pyami / 'uems/test' / f'{u}.uem').read_text().rstrip() + '\n' for u in (prot / 'test.lst').read_text().split())
    uem_blobs = all(blob(pyami / 'uems/test' / f'{u}.uem') == tree[f'uems/test/{u}.uem'] for u in t)
    res[run] = dict(pyami_head=head, refs=len(t), ref_blob_equal_upstream_commit=sum(ok.values()), truth_targets=sorted({str(p.resolve().parent) for p in t.values()}),
                    test_uem_equals_official_uems=(prot / 'test.uem').read_text() == uem_expected, official_uem_blobs_ok=uem_blobs,
                    assume_unchanged_flags=sum(1 for l in assume if l[:1].islower()))
# AISHELL-4
hf = {e['path']: e['oid'] for e in json.load(open(HERE / 'hf_aishell4_tree.json')) if e['type'] == 'file'}
lock = {f['rfilename']: f['blobId'] for f in json.load(open(BASE / 'locks/aishell4.json'))['files']}
for run in ('community-benchmark-aishell4', 'community-benchmark-independent-aishell4'):
    t, prot = truths(run)
    res[run] = dict(refs=len(t), blob_equal_hf=sum(blob(p) == hf.get(f'test/TextGrid/{u}.rttm') for u, p in t.items()),
                    lock_equal_hf=all(lock[k] == hf.get(k) for k in lock if k.startswith('test/')),
                    hf_wav_files=sum(k.startswith('test/wav/') for k in hf), truth_targets=sorted({str(p.resolve().parent) for p in t.values()}))
# VoxConverse
gh = {e['path']: e['sha'] for e in json.load(open(HERE / 'gh_voxconverse_tree.json'))['tree'] if e['type'] == 'blob'}
vlock = json.load(open(BASE / 'locks/voxconverse-refs.json'))['rttm']
for run in ('community-benchmark-voxconverse', 'community-benchmark-independent-voxconverse'):
    t, prot = truths(run)
    res[run] = dict(refs=len(t), blob_equal_upstream=sum(blob(p) == gh.get(f'test/{u}.rttm') for u, p in t.items()),
                    upstream_test_rttms=sum(1 for k in gh if k.startswith('test/') and k.endswith('.rttm')),
                    lock_equal_upstream=all(gh.get(f'test/{u}.rttm') == b for u, b in vlock.items()), lock_entries=len(vlock))
# AliMeeting
dz = ROOT / 'src/diarizen'; dhead = subprocess.check_output(['git', '-C', str(dz), 'rev-parse', 'HEAD']).decode().strip()
rel = 'recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AliMeeting/rttm'
full = (dz / rel).read_bytes()
dtree = git_tree(dz, dhead, rel)
for run in ('community-benchmark-alimeeting-channel1', 'community-benchmark-independent-alimeeting-channel1'):
    t, prot = truths(run)
    split_ok = all(p.read_bytes() == b''.join(l for l in full.splitlines(keepends=True) if l.split()[1].decode() == u) for u, p in t.items())
    res[run] = dict(refs=len(t), diarizen_head=dhead, diarizen_rttm_blob_equal_commit=blob(dz / rel) == dtree.get(rel), per_meeting_split_exact=split_ok,
                    meetings_in_full_rttm=len({l.split()[1] for l in full.splitlines()}))
# AVA-AVD
man = {r['uid']: r for r in json.load(open(ROOT / 'data/ava-avd/benchmark-excerpts/manifest.json'))}
for run in ('community-benchmark-ava-excerpts', 'community-benchmark-independent-ava-excerpts'):
    t, prot = truths(run)
    worst, bad = 0.0, []
    for u, p in t.items():
        orig = [l.split() for l in (ROOT / 'data/ava-avd' / f'{u}.original.rttm').read_text().splitlines() if l.strip()]
        mine = [l.split() for l in p.read_text().splitlines() if l.strip()]
        off = man[u]['offset']
        if len(orig) != len(mine): bad.append(u); continue
        for a, b in zip(orig, mine):
            worst = max(worst, abs(float(a[3]) - off - float(b[3])), abs(float(a[4]) - float(b[4])))
            if a[7] != b[7]: bad.append(u); break
    uems = {l.split()[0]: (float(l.split()[2]), float(l.split()[3])) for l in (prot / 'test.uem').read_text().splitlines()}
    res[run] = dict(refs=len(t), shifted_original_equal_max_abs_s=worst, label_or_count_mismatch=bad,
                    uem_all_0_300=all(v == (0.0, 300.0) for v in uems.values()), offsets=sorted({m['offset'] for m in man.values()}))
OUT.write_text(json.dumps(res, indent=1) + '\n')
for k, v in res.items(): print(k, {a: b for a, b in v.items() if a not in ('truth_targets',)})
