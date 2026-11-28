"""Build reference_registry.json: for every protocol/truth/*.rttm of the 12 scored Community-1 folders, recompute its sha256 and
re-verify, file by file, the official source it derives from.  Only entries that hold are listed.
  AMI        identical to pyannote/AMI-diarization-setup@67c2d53 only_words/rttms/test/<uri>.rttm (git blob of the local clean clone)
  AISHELL-4  identical to HF AISHELL/AISHELL-4@aada727 test/TextGrid/<uri>.rttm (blob id from hf_aishell4_tree.json)
  VoxConverse identical to joonson/voxconverse@24bf60be test/<uri>.rttm (blob id from gh_voxconverse_tree.json)
  AliMeeting per-meeting split (lines whose 2nd field is the meeting, original order) of DiariZen@844f5555
             recipes/.../AliMeeting/rttm, blob 7954ef75 (local clone blob = GitHub contents API sha)
  AVA-AVD    time shift of the local AVA-AVD RTTM (absolute video time) by -offset; listed only where the shifted file is also
             frame-identical to the authors' AVA-AVD.SpeakerDiarization.Benchmark targets (posterior_check.json).
Run: /usr/bin/python3 -I build_reference_registry.py <repo>
"""
import hashlib, json, subprocess, sys
from pathlib import Path
B = Path(sys.argv[1]).resolve(); H = B / 'audit/reaudit-community'; R = (B / '.artifacts').resolve(); O = R / 'outputs'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def blob(d): return hashlib.sha1(b'blob %d\0' % len(d) + d).hexdigest()
RUNS = {'sdm': ('community-benchmark-sdm', 'community-benchmark-independent-sdm'), 'ihm': ('community-benchmark-ihm', 'community-benchmark-independent-ihm'),
        'aishell4': ('community-benchmark-aishell4', 'community-benchmark-independent-aishell4'),
        'alimeeting': ('community-benchmark-alimeeting-channel1', 'community-benchmark-independent-alimeeting-channel1'),
        'voxconverse': ('community-benchmark-voxconverse', 'community-benchmark-independent-voxconverse'),
        'ava': ('community-benchmark-ava-excerpts', 'community-benchmark-independent-ava-excerpts')}
PYAMI = '67c2d539286e89f68952d5dcf83912bd9f01dfae'
pyami = {l.split('\t')[1]: l.split()[2] for l in subprocess.check_output(['git', '-C', str(R / 'src/pyami'), 'ls-tree', '-r', PYAMI, 'only_words/rttms/test']).decode().splitlines()}
hf = {e['path']: e['oid'] for e in json.load(open(H / 'hf_aishell4_tree.json')) if e['type'] == 'file'}
gh = {e['path']: e['sha'] for e in json.load(open(H / 'gh_voxconverse_tree.json'))['tree'] if e['type'] == 'blob'}
DZ, DZREL = '844f5555b0a98acd0931511fc641a8c5b8ba92c7', 'recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AliMeeting/rttm'
dz = subprocess.check_output(['git', '-C', str(R / 'src/diarizen'), 'show', f'{DZ}:{DZREL}'])
assert blob(dz) == json.load(open(H / 'gh_diarizen_ali_rttm.json'))['sha'] == '7954ef75c002249d956bb52469ccdb4710771318'
ava_man = {r['uid']: r for r in json.load(open(R / 'data/ava-avd/benchmark-excerpts/manifest.json'))}
ava_frames = {u: v['ref_frames_differing'] == 0 and v['uem_frames_differing'] == 0 for u, v in json.load(open(H / 'posterior_check.json'))['corpora']['ava'].items()}

refs, rejected = {}, []
def add(digest, source, derivation, path, **extra):
    e = refs.setdefault(digest, dict(source=source, derivation=derivation, files=[], **extra))
    assert e['source'] == source and e['derivation'] == derivation
    e['files'].append(str(path.relative_to(B)))

for mode, runs in RUNS.items():
    for run in runs:
        for p in sorted((B / '.artifacts/outputs' / run / 'protocol/truth').glob('*.rttm')):
            u, data = p.stem, p.read_bytes(); d = hashlib.sha256(data).hexdigest()
            if mode in ('sdm', 'ihm'):
                ok = blob(data) == pyami.get(f'only_words/rttms/test/{u}.rttm')
                src = f'https://github.com/pyannote/AMI-diarization-setup@{PYAMI}:only_words/rttms/test/{u}.rttm'; der = 'identical'
            elif mode == 'aishell4':
                ok = blob(data) == hf.get(f'test/TextGrid/{u}.rttm')
                src = f'https://huggingface.co/datasets/AISHELL/AISHELL-4@aada72727856313b19d4a030383c426364931dbf:test/TextGrid/{u}.rttm'; der = 'identical'
            elif mode == 'voxconverse':
                ok = blob(data) == gh.get(f'test/{u}.rttm')
                src = f'https://github.com/joonson/voxconverse@24bf60be297701cd7e4ef18550c6d390c1b87365:test/{u}.rttm'; der = 'identical'
            elif mode == 'alimeeting':
                part = b''.join(l for l in dz.splitlines(keepends=True) if l.split()[1].decode() == u)
                ok = bool(part) and part == data
                src = f'https://github.com/BUTSpeechFIT/DiariZen@{DZ}:{DZREL}'
                der = f'per-meeting split of blob 7954ef75c002249d956bb52469ccdb4710771318 (lines with file field {u}, original order)'
            else:
                orig = R / 'data/ava-avd' / f'{u}.original.rttm'; off = ava_man[u]['offset']
                o = [l.split() for l in orig.read_text().splitlines() if l.strip()]; m = [l.split() for l in data.decode().splitlines() if l.strip()]
                ok = (len(o) == len(m) and all(a[1] == b[1] == u and a[7] == b[7] and abs(float(a[3]) - off - float(b[3])) < 1e-9 and abs(float(a[4]) - float(b[4])) < 1e-9
                                               for a, b in zip(o, m)) and ava_frames.get(u, False))
                src = ('https://huggingface.co/aplaquet/IS2024-powerset-calibration@f16484dff77dfee6ded6897880dfc9c786b1b49c:model_inference/'
                       f'pretrained_checkpoint_@AVA-AVD.SpeakerDiarization.Benchmark.test@ava_avd.inf.parquet (uri {u}, ref_* and uem frame targets)')
                der = (f'time shift of .artifacts/data/ava-avd/{u}.original.rttm by -{off} s (sha256 {sha(orig)}); the result is frame-identical '
                       '(5/293 s frames, every chunk, every speaker column, and UEM [0,300]) to the authors\' published AVA-AVD Benchmark targets')
                if ok:
                    add(d, src, der, p, limits='frame-level identity with the authors\' benchmark targets, not byte identity with an AVA-AVD '
                        'release file: the official annotation archive (locks/ava-avd.json, sha256 7358c3b0...) is absent from disk and was not re-read')
                    continue
            if ok: add(d, src, der, p)
            else: rejected.append(str(p.relative_to(B)))
out = dict(auditor='independent re-audit (fresh context)', written_by='audit/reaudit-community/build_reference_registry.py',
           scope='protocol/truth/*.rttm of the 12 scored Community-1 folders (6 conditions, A and B)', references=refs, rejected=rejected)
(H / 'reference_registry.json').write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')
print('entries', len(refs), 'files', sum(len(e['files']) for e in refs.values()), 'rejected', rejected)
