"""Fresh-inference check of every BASELINE READY inference path on a representative sample (PROTOCOL.md "Single command:
reuse verification and fresh-sample verification").

    python3 tools/fresh_sample_check.py [MODEL ...]      # default: every READY model

For each model the runner that produced the scored folders is started from nothing on a representative sample, in a new
folder outputs/fresh-sample-<time>/<model>/..., and its outputs are compared with the stored scored outputs of the same sample:
  community  recipes/community_benchmark.py, one sample per corpus input path (AMI SDM EN2002a, IHM, AISHELL-4, AliMeeting channel 1,
             VoxConverse, AVA-AVD excerpts; shortest recording of >= 15 s; GPU, installation A)  RTTM bytes
  lseend     recipes/lseend_official_test_step.py --split test (pilot, CPU)         logits (every HDF5 dataset)
  diarizen   recipes/ami.py {diarizen,diarizen-v2} smoke, AMI SDM EN2002b, release batch 32 as the scored b32 runs (GPU)  RTTM bytes
  dicow      tools/dicow_group_size_pilot.py, LibriSpeechMix-2 256-511 (production launcher, GPU)  speaker batches and tokens
  dixtral    tools/dixtral_readme_command_check.py, LibriSpeechMix-2 group-00032 (official README path, GPU)  hypothesis files
Every GPU job takes the leases its runner takes in the single command.  Writes evidence/inputs/fresh-sample-check-<time>.json,
with stored_sha256[model] = the SHA-256 of every stored file each comparison read, so that tools/acceptance_test.py can tell
evidence about outputs that were replaced since (stale) from current evidence. A comparison of zero files is never identical.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

base = Path(__file__).resolve().parents[1]
r = (base/'.artifacts').resolve()
E = lambda env: str(r/'env'/env/'bin/python')
stamp = time.strftime('%Y%m%d-%H%M')
top = r/'outputs'/f'fresh-sample-{stamp}'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ENV = dict(os.environ, HF_HUB_OFFLINE='1', HF_HUB_CACHE=str(r/'hub'), PYANNOTE_METRICS_ENABLED='0', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
           PATH='/home/yereum/miniconda3/bin:'+os.environ.get('PATH', ''))


def run(cmd, log, env=ENV):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('w') as stream:
        done = subprocess.run([str(c) for c in cmd], cwd=base, env=env, stdout=stream, stderr=subprocess.STDOUT)
    return done.returncode


def rttm_compare(fresh, stored):
    a, b = Path(fresh).read_bytes(), Path(stored).read_bytes()
    la, lb = a.splitlines(), b.splitlines()
    return dict(fresh=str(fresh), stored=str(stored), byte_identical=a == b, lines=[len(la), len(lb)],
                lines_only_fresh=len(set(la)-set(lb)), lines_only_stored=len(set(lb)-set(la)),
                speakers=[len({l.split()[7] for l in x if l.strip()}) for x in (la, lb)])


# Community-1: one sample per corpus-specific input path, each run exactly as its scored run was started (same mode and input flags,
# installation A), the shortest recording of at least 15 s (--pilot) plus the earlier AMI SDM EN2002a.
COMMUNITY_PATHS = [('sdm', ['--pilot-uri', 'EN2002a'], 'community-benchmark-sdm'), ('ihm', [], 'community-benchmark-ihm'),
                   ('aishell4', [], 'community-benchmark-aishell4'),
                   ('alimeeting', ['--alimeeting-channel', '1'], 'community-benchmark-alimeeting-channel1'),
                   ('voxconverse', [], 'community-benchmark-voxconverse'), ('ava', ['--ava-excerpts'], 'community-benchmark-ava-excerpts')]


def community():
    samples, stored_files = [], []
    for mode, extra, scored in COMMUNITY_PATHS:
        dest = top/f'community-{scored}'
        code = run(['flock', r/'large-gpu.lock', E('community'), 'recipes/community_benchmark.py', mode, dest, '--pilot', *extra,
                    '--device', 'cuda'], top/f'community-{scored}.log')
        fresh = sorted(dest.glob('*/rttm/*.rttm')) if code == 0 else []
        entry = dict(path=mode, flags=extra, scored_run=scored, returncode=code, fresh_rttm=len(fresh))
        if len(fresh) == 1:
            stored = sorted((r/'outputs'/scored).glob(f'*/rttm/{fresh[0].name}'))
            entry.update(sample=fresh[0].stem, **(rttm_compare(fresh[0], stored[0]) if len(stored) == 1 else dict(byte_identical=False, stored=None)))
            stored_files += [str(s) for s in stored[:1]]
        samples.append(entry)
    ok = bool(samples) and all(s['returncode'] == 0 and s.get('byte_identical') is True for s in samples)
    return dict(returncode=max(s['returncode'] for s in samples), byte_identical=ok, samples=samples, stored_files=stored_files,
                sample=', '.join(f"{s['path']} {s.get('sample')}" for s in samples))


def lseend():
    dest = top/'lseend-test-pilot'
    code = run(['env', f'PYTHONPATH={r}/env/lseend-lightning-overlay', E('lseend'), 'recipes/lseend_official_test_step.py', '--split', 'test',
                '--output', dest], top/'lseend.log')
    if code:
        return dict(returncode=code)
    compare = r'''
import h5py, json, sys, numpy as np
from pathlib import Path
fresh, stored = Path(sys.argv[1]), Path(sys.argv[2])
out = {}
for f in sorted(fresh.glob('*.h5')):
    with h5py.File(f) as a, h5py.File(stored/f.name) as b:
        names = []
        a.visit(lambda n: names.append(n) if isinstance(a[n], h5py.Dataset) else None)
        out[f.stem] = dict(datasets=len(names), stored=str(stored/f.name),
                           identical=bool(names) and all(np.array_equal(a[n][()], b[n][()]) for n in names))
print(json.dumps(out))
'''
    result = json.loads(subprocess.check_output([E('lseend'), '-c', compare, str(dest), str(r/'outputs/lseend-native-test')], text=True))
    return dict(returncode=0, sample=f'AMI test {", ".join(result)} (the runner\'s pilot recording)', recordings=result,
                stored_files=[v['stored'] for v in result.values()],
                identical=bool(result) and all(v['identical'] is True and v['datasets'] > 0 for v in result.values()))


def diarizen():
    out = {}
    wav = top/'inputs/EN2002b.wav'  # named by the session, so the RTTM carries the same recording id as the scored run
    wav.parent.mkdir(parents=True, exist_ok=True)
    if not wav.exists():
        wav.symlink_to(r/'data/ami/sdm/EN2002b.Array1-01.wav')
    # The scored measurement is the release batch 32 (recipes/remediation_diarizen_batch32.sh: config.toml, no --diarizen-batch,
    # both GPU leases, expandable_segments allocator), so the fresh run takes exactly that path and is compared with its b32 RTTM.
    scored = (('diarizen', 'diarizen-b32-sdm'), ('diarizen-v2', 'diarizen-v2-b32-sdm'))
    for model, stored in scored:
        dest = top/f'{model}-sdm-EN2002b'
        code = run(['flock', r/'large-gpu.lock', 'flock', r/'dicow-second-gpu.lock', E('diarizen-gpu'), 'recipes/ami.py', model, 'smoke',
                    dest, '--smoke-file', wav], top/f'{model}.log',
                   env=dict(ENV, OMP_NUM_THREADS='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))  # the b32 recipe's environment
        out[model] = dict(returncode=code, **(rttm_compare(dest/'EN2002b.rttm', r/'outputs'/stored/'EN2002b.rttm') if code == 0 else {}))
    return dict(sample='AMI SDM EN2002b, both checkpoints, batch 32', input_sha256=sha(wav),
                stored_files=[str(r/'outputs'/s/'EN2002b.rttm') for _, s in scored], **out)


def dicow():
    name = f'fresh-sample-{stamp}-dicow'
    code = run(['env', f'DICOW_PILOT_NAME={name}', 'python3', 'tools/dicow_group_size_pilot.py'], top/'dicow.log')
    evidence = base/'evidence/inputs'/f'{name}.json'
    data = json.loads(evidence.read_bytes()) if evidence.is_file() else None
    stored = r/'outputs/dicow-lsmix-2-oracle-ctc-native'
    return dict(returncode=code, sample='LibriSpeechMix 2 speakers, recordings 256-511, oracle turns', evidence=str(evidence.relative_to(base)),
                stored_files=[str(stored/f'group-{g:05d}/speaker-batches/identity.json') for g in range(256, 512, 32)],
                summary={k: v for k, v in (data or {}).items() if not isinstance(v, (list, dict))})


def dixtral():
    tag = f'fresh-sample-{stamp}'
    code = run(['python3', 'tools/dixtral_readme_command_check.py', '--tag', tag, 'dixtral-asr-torch210-lsmix-2-primary', 'group-00032'],
               top/'dixtral.log')
    found = sorted((base/'evidence/inputs').glob(f'dixtral-readme-command-check*{tag}*.json'))
    rows = json.loads(found[-1].read_bytes()).get('rows', []) if found else []
    return dict(returncode=code, sample='LibriSpeechMix 2 speakers, group-00032 (recordings 32-63)', evidence=[str(f.relative_to(base)) for f in found],
                stored_files=[str(p) for p in sorted((r/'outputs/dixtral-asr-torch210-lsmix-2-primary/group-00032').glob('attempt-*/completed.json'))],
                rows=[{k: row.get(k) for k in ('group', 'recordings', 'byte_identical_hypothesis_and_reference_files', 'sessions_with_different_error_counts',
                                               'cp_errors')} for row in rows])


CHECKS = dict(community=community, lseend=lseend, diarizen=diarizen, dicow=dicow, dixtral=dixtral)
models = sys.argv[1:] or list(CHECKS)
top.mkdir(parents=True)
result = dict(created=stamp, folder=str(top), models={},
              tool_sha256=__import__('hashlib').sha256(Path(__file__).read_bytes()).hexdigest())  # audit remediation: staleness check
target = base/'evidence/inputs'/f'fresh-sample-check-{stamp}.json'
for model in models:
    print('#', model, time.strftime('%H:%M:%S'), flush=True)
    result['models'][model] = CHECKS[model]()
    target.write_text(json.dumps(result, indent=1, sort_keys=True)+'\n')
    print(json.dumps(result['models'][model])[:600], flush=True)
def identical(model, res):
    """True when the fresh outputs equal the stored ones (the criterion of each check); never true for a comparison of nothing."""
    count = lambda x: isinstance(x, int) and not isinstance(x, bool) and x > 0
    if model in ('community',):
        return res.get('returncode') == 0 and res.get('byte_identical') is True
    if model == 'lseend':
        recordings = res.get('recordings')
        return res.get('returncode') == 0 and res.get('identical') is True and isinstance(recordings, dict) and bool(recordings) and all(
            isinstance(v, dict) and v.get('identical') is True and count(v.get('datasets')) for v in recordings.values())
    if model == 'diarizen':
        return all(res.get(m, {}).get('returncode') == 0 and res[m].get('byte_identical') is True for m in ('diarizen', 'diarizen-v2'))
    if model == 'dicow':
        s = res.get('summary', {})
        return res.get('returncode') == 0 and count(s.get('recordings')) and all(s.get(k) == s['recordings'] for k in
                                                                               ('same_input_tensor_hashes', 'same_generation_settings', 'same_labels', 'same_tokens'))
    if model == 'dixtral':
        # every recording has a hypothesis and a reference file: [identical, compared] must be [2n, 2n] for n recordings
        return res.get('returncode') == 0 and bool(res.get('rows')) and all(
            count(r.get('recordings')) and r['byte_identical_hypothesis_and_reference_files'] == [2*r['recordings'], 2*r['recordings']]
            and not r['sessions_with_different_error_counts'] for r in res['rows'])
    return False


result['identical'] = {m: identical(m, res) for m, res in result['models'].items()}
result['stored_sha256'] = {m: {f: sha(f) for f in res.get('stored_files', []) if Path(f).is_file()} for m, res in result['models'].items()}
target.write_text(json.dumps(result, indent=1, sort_keys=True)+'\n')
print('wrote', target, 'identical:', result['identical'])
sys.exit(0 if all(result['identical'].values()) else 1)
