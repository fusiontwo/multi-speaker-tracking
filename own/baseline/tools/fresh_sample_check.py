"""Fresh-inference check of every BASELINE READY inference path on a representative sample (PROTOCOL.md "Single command:
reuse verification and fresh-sample verification").

    python3 tools/fresh_sample_check.py [MODEL ...]      # default: every READY model

For each model the runner that produced the scored folders is started from nothing on a representative sample, in a new
folder outputs/fresh-sample-<time>/<model>/..., and its outputs are compared with the stored scored outputs of the same sample:
  community  recipes/community_benchmark.py, one sample per corpus input path (AMI SDM EN2002a, IHM, AISHELL-4, AliMeeting channel 1,
             VoxConverse, AVA-AVD excerpts; shortest recording of >= 15 s; GPU, installation A)  RTTM bytes
  lseend     recipes/lseend_official_test_step.py --split test (pilot, CPU)         logits (every HDF5 dataset)
  diarizen   recipes/ami.py {diarizen,diarizen-v2} smoke, AMI SDM EN2002b, release batch 32 as the scored b32 runs (GPU)  RTTM bytes
  dicow      the untouched official tree, installation a, as the whole-condition decodes of record ran (one src/main.py process,
             both leases): LibriSpeechMix 2 speakers, the condition's first 16 recordings with oracle turns, the same recordings with
             installation a's DiariZen segments, and the official segment driver on the first 4 (GPU)  per-recording WER files, RTTM bytes
  dixtral    tools/dixtral_readme_command_check.py, LibriSpeechMix-2 group-00032 (official README path, GPU)  hypothesis files
Every GPU job takes the leases its runner takes in the single command.  Writes evidence/inputs/fresh-sample-check-<time>.json,
with stored_sha256[model] = the SHA-256 of every stored file each comparison read, so that tools/acceptance_test.py can tell
evidence about outputs that were replaced since (stale) from current evidence. A comparison of zero files is never identical.
"""
import gzip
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
    """Official DiCoW tree, installation a (user directive 2026-11-28 §9 DiCoW: the official tree is the baseline path), one sample per
    inference path of the approved scope, each in a new folder and compared with the stored measurement of record:
    - oracle decode: the first 16 cuts of the LibriSpeechMix 2-speaker manifest (32 items = the whole decode's first 16 batches of
      per_device_eval_batch_size 2), command as tools/dicow_official_tree_check.py --condition; files ref.json, tcp_wer_hyp.json,
      tc_orc_wer_hyp.json of every recording against the stored whole-condition decode of installation a;
    - DiariZen-segment decode: the same first cuts (extended to an even item count, so the batches are again the whole decode's
      first ones) with the segments of installation a's passed driver record, +decode=dicow_v3_beam_joint_diar; same files;
    - segment driver: utils/diarizen_diar.py on the first 4 cuts, environment and overlay as tools/dicow_official_diar.py; every
      RTTM against the driver attempt of record."""
    env_name, oracle_run, diar_run = 'dicow-official-torch270', 'dicow-lsmix-2-oracle-ctc-native', 'dicow-lsmix-2-diar-direct-ctc-native'
    load = lambda p: json.loads(Path(p).read_bytes())
    tree_a = {k: load(base/'evidence/inputs'/f'dicow-official-tree-condition-a-{k}.json') for k in (oracle_run, diar_run)}
    driver_a = load(base/'evidence/inputs'/f'dicow-official-diarizen-driver-{diar_run}.json')
    assert all(v['returncode'] == 0 and v['official_env'] == env_name for v in tree_a.values()) and driver_a['passed'] is True
    pristine = r/tree_a[oracle_run]['official_tree']
    cuts = [json.loads(l) for l in gzip.open(tree_a[oracle_run]['manifest'], 'rt')]
    diar = {c['id']: c for c in map(json.loads, gzip.open(driver_a['diar_manifest'], 'rt'))}
    speakers = lambda c: {s['speaker'] for s in (c.get('supervisions') or [s for x in c.get('tracks', []) for s in x.get('cut', {}).get('supervisions', [])])}
    k = 16
    while sum(len(speakers(diar[c['id']])) for c in cuts[:k]) % 2:
        k += 1
    uid = lambda c: c['id'] if c['type'] == 'MixedCut' else c['recording']['id']
    out, stored_files = dict(sample=f'LibriSpeechMix 2 speakers: first 16 (oracle) / {k} (DiariZen segments) / 4 (driver) recordings'), []
    leases = ['flock', str(r/'large-gpu.lock'), 'flock', str(r/'dicow-second-gpu.lock')]

    def write(path, rows):
        with gzip.open(path, 'wt') as stream:
            for row in rows:
                stream.write(json.dumps(row)+'\n')

    def decode(name, n, segments):
        dest = top/f'dicow-{name}'
        (dest/'decode').mkdir(parents=True)
        ref = dest/'mini.jsonl.gz'
        write(ref, cuts[:n])
        command = [E(env_name), str(pristine/'src/main.py'), '+decode=dicow_v3_beam_joint'+('_diar' if segments else ''), f'model.whisper_model={r}/models/dicow',
                   f'data.train_cutsets=[{ref}]', f'data.dev_cutsets=[{ref}]', f'data.eval_cutsets=[{ref}]',
                   'training.save_visualizations=false', 'training.do_train=false', 'training.decode_only=true']
        if segments:
            hyp = dest/'mini-diar.jsonl.gz'
            write(hyp, [diar[c['id']] for c in cuts[:n]])
            command += [f'data.dev_diar_cutsets=[{hyp}]', f'data.eval_diar_cutsets=[{hyp}]']
        env = dict(os.environ, PYTHONPATH=f'{pristine}/src:{pristine}', HF_HUB_OFFLINE='1', HF_HUB_CACHE=str(r/'hub'), WANDB_MODE='disabled',
                   MANIFEST_DIR=str(r/'data/manifests'), MANIFEST_DIR_DIAR=str(r/'data/manifests-diar'), EXPERIMENT_PATH=str(dest/'decode'),
                   MUSAN_ROOT=str(r/'data'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
        for key in ('DICOW_CUDA_MEMORY_FRACTION', 'REPRO_CUDA_MEMORY_FRACTION', 'DICOW_BATCH_CHECKPOINTS', 'DICOW_CACHE_CUT_FEATURES'):
            env.pop(key, None)
        with (dest/'decode.log').open('x') as log:
            log.write('COMMAND '+json.dumps(command)+'\n'); log.flush()
            code = subprocess.run(leases+command, cwd=dest/'decode', env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        stored_wer = next(Path(tree_a[segments and diar_run or oracle_run]['official_attempt']).joinpath('decode').rglob('wer'))
        fresh_wer = next((dest/'decode').rglob('wer'), None)
        same = compared = 0
        for c in cuts[:n]:
            for f in sorted((stored_wer/uid(c)).iterdir()):
                stored_files.append(str(f))
                compared += 1
                same += bool(fresh_wer) and (fresh_wer/uid(c)/f.name).is_file() and (fresh_wer/uid(c)/f.name).read_bytes() == f.read_bytes()
        return dict(returncode=code, recordings=n, command=command, files=[same, compared])

    out['oracle'] = decode('oracle', 16, False)
    out['diarizen_segments'] = decode('diarizen-segments', k, True)
    dest = top/'dicow-segment-driver'
    (dest/'rttm').mkdir(parents=True)
    write(dest/'mini.jsonl.gz', cuts[:4])
    command = [E(driver_a['diarizen_env']), str(pristine/'utils/diarizen_diar.py'), f"--model={driver_a['model']}",
               f"--input_cutset={dest/'mini.jsonl.gz'}", f"--output_dir={dest/'rttm'}"]
    env = dict(os.environ, HF_HUB_OFFLINE='1', HF_HUB_CACHE=str(r/'hub'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONPATH=f"{r}/env/dicow-diarizen-driver-overlay-a:{r}/src/dicow-diarizen-root-a")
    with (dest/'driver.log').open('x') as log:
        code = subprocess.run(leases+command, cwd=pristine, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    same = 0
    for c in cuts[:4]:
        f = Path(driver_a['attempt'])/'rttm'/f'{uid(c)}.rttm'
        stored_files.append(str(f))
        same += (dest/'rttm'/f.name).is_file() and (dest/'rttm'/f.name).read_bytes() == f.read_bytes()
    out['segment_driver'] = dict(returncode=code, recordings=4, command=command, files=[same, 4])
    return dict(out, stored_files=stored_files)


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
    if model == 'dicow':  # every sample ran (exit 0) and every stored file it was compared with is byte-identical
        return all(res.get(k, {}).get('returncode') == 0 and count(res[k].get('files', [0, 0])[1]) and res[k]['files'][0] == res[k]['files'][1]
                   for k in ('oracle', 'diarizen_segments', 'segment_driver'))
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
