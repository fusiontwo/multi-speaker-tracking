"""Decode a few recordings with the UNTOUCHED official DiCoW commit and compare with the production run.

    python3 tools/dicow_official_tree_check.py NAME PRODUCTION_RUN GROUP [--first N]

PRODUCTION_RUN is a folder under .artifacts/outputs (for example dicow-lsmix-3-oracle-ctc-native) and GROUP one of its
completed groups.  The first N recordings of that group (a whole number of two-speaker evaluation batches) are decoded by
`src/main.py` of .artifacts/src/ts-asr-pristine-4f100c039dd1 (git archive of the pinned commit: no local change, no
wrapper, no feature cache, no allocator limit) with the official decode profile, and every per-recording reference file,
hypothesis file and error count is compared with what the production path (src/ts-asr-cuda-ctc + wrappers) stored.
Only the model path, the cutset lists and the unused training cutset differ from `+decode=dicow_v3_beam_joint[_diar]`.
The official code needs about 13 GiB, so both GPU leases are held while it runs.
Writes evidence/inputs/dicow-official-tree-<NAME>.json.

    python3 tools/dicow_official_tree_check.py NAME PRODUCTION_RUN --condition

--condition (used by tools/dicow_official_full.py; user directive 2026-11-28 §9 DiCoW, the official tree is the baseline path):
ONE src/main.py process decodes the condition's whole official manifest (data/manifests/<stem>.jsonl.gz, as registered in
tools/dicow_runs.conditions), exactly as the release runs a test set: per_device_eval_batch_size 2 over the sequential
per-speaker instances of the whole cut list, so no group boundary can change a batch. Before decoding it checks that the
manifest's SHA-256 is the scored run's cutsets.json 'ref' and that its cuts equal every scored group's cuts concatenated in
group order (diarization-conditioned runs: the same for the diarization manifest named by cutsets.json 'diar'). The official
tcpWER is main.py's own result, the 'Metrics {...}' line it logs; all_session_wer.csv must hold every recording of the
condition exactly once, and its per-session errors and lengths must sum to main.py's totals (a cross-check, not a second
scorer). Identity with the production (modified-tree) files is recorded per group as a diagnostic only, never as a gate.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
sys.path.insert(0, str(base/'tools'))
from native_speaker_batches import cut_speakers

parser = argparse.ArgumentParser()
parser.add_argument('name')
parser.add_argument('run')
parser.add_argument('group', nargs='?')
parser.add_argument('--first', type=int, default=32)
parser.add_argument('--whole', action='store_true', help='decode every recording of the group (no truncation): whole-condition evidence')
parser.add_argument('--condition', action='store_true', help='decode the whole condition manifest in one official process')
parser.add_argument('--reuse', help='compare a finished official attempt (e.g. attempt-001) of this NAME instead of decoding again')
parser.add_argument('--diar-manifest', type=Path, help='with --condition: the diarization cut set produced by the official segment driver '
                    '(utils/diarizen_diar.py + utils/prepare_diar_cutset_from_rttm_dir.py, tools/dicow_official_diar.py) instead of the '
                    'scored run\'s; its cut ids must be the condition\'s, in order')
args = parser.parse_args()
pristine = Path(os.environ.get('DICOW_PRISTINE_TREE', root/'src/ts-asr-pristine-4f100c039dd1'))  # a second installation has its own copy
OFFICIAL_ENV = os.environ.get('DICOW_OFFICIAL_ENV')
# audit/asr/FINDINGS.md (verification gaps): the official environment must be named and must not be a production environment
assert OFFICIAL_ENV and OFFICIAL_ENV.startswith('dicow-official-'), 'set DICOW_OFFICIAL_ENV to an official environment (dicow-official-*)'
tree = subprocess.check_output(['git', '-C', str(root/'src/ts-asr'), 'ls-tree', '-r', '4f100c039dd14e4a329afb9e5159eba70bd634aa'], text=True)
for line in tree.splitlines():  # every file of the export equals the commit's blob
    mode, kind, blob, path = line.split(None, 3)
    data = (pristine/path).read_bytes()
    assert hashlib.sha1(b'blob %d\0' % len(data)+data).hexdigest() == blob, path
if args.condition:
    import ast, math, time
    from dicow_runs import conditions as registered, predicted_path, aligned_path, reference_path
    assert args.group is None and not args.reuse, '--condition takes no GROUP and no --reuse'
    run = root/'outputs'/args.run
    split = args.run.removeprefix('dicow-').split('-oracle')[0].split('-diar')[0]
    spec, = [c for c in registered if c[1] == split]
    recorded = json.loads((run/'cutsets.json').read_bytes())
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    load = lambda p: [json.loads(l) for l in gzip.open(p, 'rt')]
    groups = sorted(p.name for p in run.glob('group-*'))
    completed = {g: [p for p in (run/g).glob('attempt-*') if (p/'completed.json').is_file()] for g in groups}
    assert groups and all(len(v) == 1 for v in completed.values()), f'scored run incomplete: {[g for g, v in completed.items() if len(v) != 1][:5]}'
    manifest = reference_path(spec[5])
    assert sha(manifest) == recorded['ref'], 'the official manifest is not the cut list of the scored run'
    cut_list = load(manifest)
    assert cut_list == [c for g in groups for c in load(completed[g][0]/'reference.jsonl.gz')], 'manifest != scored groups concatenated'
    assert len(cut_list) == spec[2], f'{len(cut_list)} cuts, the condition has {spec[2]}'
    diar = None
    if args.diar_manifest is not None:  # the official driver's segments (user overnight directive: official segment driver)
        assert recorded.get('diar'), '--diar-manifest given for an oracle condition'
        diar = args.diar_manifest.resolve()
        assert [c['id'] for c in load(diar)] == [c['id'] for c in cut_list], 'driver diarization cut ids != the condition manifest'
    elif recorded.get('diar'):
        candidates = [p for p in (predicted_path(split), aligned_path(split)) if p.is_file() and sha(p) == recorded['diar']]
        assert candidates, 'no diarization manifest with the SHA-256 the scored run recorded'
        diar = candidates[0]
        assert load(diar) == [c for g in groups for c in load(completed[g][0]/'diarization.jsonl.gz')], 'diarization manifest != groups'
    uid = lambda c: c['id'] if c['type'] == 'MixedCut' else c['recording']['id']
    expected_ids = [uid(c) for c in cut_list]
    assert len(expected_ids) == len(set(expected_ids))
    out = root/'outputs'/f'dicow-official-tree-{args.name}'
    attempt = out/f"attempt-{len(list(out.glob('attempt-*')))+1:03d}"
    (attempt/'decode').mkdir(parents=True)
    started_unix = time.time()
    command = [str(root/'env'/OFFICIAL_ENV/'bin/python'), str(pristine/'src/main.py'),
               '+decode=dicow_v3_beam_joint'+('_diar' if diar else ''), f'model.whisper_model={root}/models/dicow',
               f'data.train_cutsets=[{manifest}]', f'data.dev_cutsets=[{manifest}]', f'data.eval_cutsets=[{manifest}]',
               'training.save_visualizations=false', 'training.do_train=false', 'training.decode_only=true']
    if diar:
        command += [f'data.dev_diar_cutsets=[{diar}]', f'data.eval_diar_cutsets=[{diar}]']
    (attempt/'command.json').write_text(json.dumps(command, indent=2)+'\n')
    env = dict(os.environ, PYTHONPATH=f'{pristine}/src:{pristine}', HF_HUB_OFFLINE='1', HF_HUB_CACHE=str(root/'hub'), WANDB_MODE='disabled',
               MANIFEST_DIR=str(root/'data/manifests'), MANIFEST_DIR_DIAR=str(root/'data/manifests-diar'), EXPERIMENT_PATH=str(attempt/'decode'),
               MUSAN_ROOT=str(root/'data'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    for key in ('DICOW_CUDA_MEMORY_FRACTION', 'REPRO_CUDA_MEMORY_FRACTION', 'DICOW_BATCH_CHECKPOINTS', 'DICOW_CACHE_CUT_FEATURES'):
        env.pop(key, None)
    with (attempt/'decode.log').open('x') as log:
        log.write('COMMAND ' + json.dumps(command) + '\n')
        log.flush()
        code = subprocess.run(['flock', str(root/'large-gpu.lock'), 'flock', str(root/'dicow-second-gpu.lock'), *command],
                              cwd=attempt/'decode', env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    result = dict(name=args.name, production_run=args.run, full_condition=True, returncode=code, official_env=OFFICIAL_ENV,
                  official_python=command[0], official_attempt=str(attempt), official_log=str(attempt/'decode.log'), started_unix=started_unix,
                  finished_unix=time.time(), official_tree=str(pristine.relative_to(root)), official_commit='4f100c039dd14e4a329afb9e5159eba70bd634aa',
                  official_tree_files_equal_commit_blobs=len(tree.splitlines()), official_command=command,
                  manifest=str(manifest), manifest_sha256=sha(manifest), diarization_manifest=str(diar) if diar else None,
                  diarization_manifest_sha256=sha(diar) if diar else None, condition_recordings=len(expected_ids),
                  tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    target = base/f'evidence/inputs/dicow-official-tree-{args.name}.json'
    if code:
        (attempt/'failed.json').write_text(json.dumps(dict(returncode=code))+'\n')
        target.write_text(json.dumps(result, indent=1, sort_keys=True)+'\n')
        raise SystemExit(f'official tree failed (exit {code}), see {attempt}/decode.log')
    lines = [l for l in (attempt/'decode.log').read_text(errors='replace').splitlines() if l.startswith('Metrics {')]
    assert len(lines) == 1, f'{len(lines)} Metrics lines in the official log'
    metrics = ast.literal_eval(lines[0][len('Metrics '):])
    pick = lambda suffix: [v for k, v in metrics.items() if k.endswith(suffix) and k.startswith('test_')]
    (wer,), (errors,), (length,) = pick('_tcp_wer'), pick('_tcp_errors'), pick('_tcp_length')
    table_path, = (attempt/'decode').rglob('all_session_wer.csv')
    with table_path.open() as stream:
        table = list(csv.DictReader(stream))
    seen = [row['session_id'] for row in table]
    assert len(seen) == len(set(seen)) and sorted(seen) == sorted(expected_ids), 'all_session_wer.csv does not hold every recording once'
    session = {row['session_id']: [int(float(row['tcp_errors'])), int(float(row['tcp_length']))] for row in table}
    total_errors, total_length = sum(v[0] for v in session.values()), sum(v[1] for v in session.values())
    agree = total_errors == errors and total_length == length and math.isclose(total_errors/total_length, wer, rel_tol=0, abs_tol=1e-12)
    diagnostic = {}
    for g in groups:  # identity with the production files: reported, never a gate
        ours_table, = (completed[g][0]/'decode').rglob('all_session_wer.csv')
        files = same = 0
        for s in (row['session_id'] for row in csv.DictReader(ours_table.open())):
            for name in ('tcp_wer_hyp.json', 'ref.json'):
                x, y = table_path.parent/'wer'/s/name, ours_table.parent/'wer'/s/name
                files += 1
                same += x.is_file() and y.is_file() and x.read_bytes() == y.read_bytes()
        diagnostic[g] = [same, files]
    result.update(sessions=session, official_all_session_wer=str(table_path), official_all_session_wer_sha256=sha(table_path),
                  official_metrics={k: v for k, v in metrics.items() if '_tcp_' in k or '_cp_' in k},
                  tcp_errors=int(errors), tcp_length=int(length), tcpWER_percent=100*wer, per_session_sums=[total_errors, total_length],
                  per_session_sums_agree_with_main_py=agree, identical_to_modified_tree=diagnostic)
    target.write_text(json.dumps(result, indent=1, sort_keys=True)+'\n')
    print(json.dumps({k: result[k] for k in ('name', 'condition_recordings', 'tcp_errors', 'tcp_length', 'tcpWER_percent',
                                             'per_session_sums_agree_with_main_py')}))
    raise SystemExit(0 if agree else 1)
production, = [p for p in (root/'outputs'/args.run/args.group).glob('attempt-*') if (p/'completed.json').is_file()]


def cuts(path):
    with gzip.open(path, 'rt') as stream:
        return [json.loads(line) for line in stream]


reference = cuts(production/'reference.jsonl.gz')
diarization = cuts(production/'diarization.jsonl.gz') if (production/'diarization.jsonl.gz').is_file() else None
inputs = diarization or reference
count = total = 0
for cut in inputs:  # stop at the first even number of evaluation speakers at or after --first recordings
    count += 1
    total += len(cut_speakers(cut))
    if not args.whole and count >= args.first and total % 2 == 0:
        break
assert args.whole or total % 2 == 0
assert not args.whole or count == len(inputs)
out = root/'outputs'/f'dicow-official-tree-{args.name}'
import time
started_unix = time.time()
attempt = out/(args.reuse or f"attempt-{len(list(out.glob('attempt-*')))+1:03d}")
(attempt/'decode').mkdir(parents=True, exist_ok=bool(args.reuse))


def write(path, rows):
    with gzip.open(path, 'wt') as stream:
        for row in rows:
            stream.write(json.dumps(row)+'\n')


ref = attempt/'reference.jsonl.gz'
if args.reuse:  # the inputs of the finished attempt must be the ones this call would write
    with gzip.open(ref, 'rt') as stream:
        assert [json.loads(line) for line in stream] == reference[:count]
else:
    write(ref, reference[:count])
command = [str(root/'env'/OFFICIAL_ENV/'bin/python'), str(pristine/'src/main.py'),
           '+decode=dicow_v3_beam_joint'+('_diar' if diarization else ''), f'model.whisper_model={root}/models/dicow',
           f'data.train_cutsets=[{ref}]', f'data.dev_cutsets=[{ref}]', f'data.eval_cutsets=[{ref}]',
           'training.save_visualizations=false', 'training.do_train=false', 'training.decode_only=true']
if diarization:
    hyp = attempt/'diarization.jsonl.gz'
    if not args.reuse:
        write(hyp, diarization[:count])
    command += [f'data.dev_diar_cutsets=[{hyp}]', f'data.eval_diar_cutsets=[{hyp}]']
if args.reuse:
    assert json.loads((attempt/'command.json').read_bytes()) == command, 'the finished attempt ran another command'
else:
    (attempt/'command.json').write_text(json.dumps(command, indent=2)+'\n')
env = dict(os.environ, PYTHONPATH=f'{pristine}/src:{pristine}', HF_HUB_OFFLINE='1', HF_HUB_CACHE=str(root/'hub'), WANDB_MODE='disabled',
           MANIFEST_DIR=str(root/'data/manifests'), MANIFEST_DIR_DIAR=str(root/'data/manifests-diar'), EXPERIMENT_PATH=str(attempt/'decode'),
           MUSAN_ROOT=str(root/'data'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
for key in ('DICOW_CUDA_MEMORY_FRACTION', 'REPRO_CUDA_MEMORY_FRACTION', 'DICOW_BATCH_CHECKPOINTS', 'DICOW_CACHE_CUT_FEATURES'):
    env.pop(key, None)
if args.reuse:  # a reused attempt must have finished: its own log, no failure record, the official interpreter in the log
    log_text = (attempt/'decode.log').read_text(errors='replace') if (attempt/'decode.log').is_file() else ''
    assert log_text and not (attempt/'failed.json').exists(), 'the reused attempt has no log or failed'
    done = subprocess.CompletedProcess(command, 0)
else:
    with (attempt/'decode.log').open('x') as log:
        log.write('COMMAND ' + json.dumps(command) + '\n')  # names the official interpreter for the both-sides rule
        log.flush()
        done = subprocess.run(['flock', str(root/'large-gpu.lock'), 'flock', str(root/'dicow-second-gpu.lock'), *command],
                              cwd=attempt/'decode', env=env, stdout=log, stderr=subprocess.STDOUT)
if done.returncode:
    (attempt/'failed.json').write_text(json.dumps(dict(returncode=done.returncode))+'\n')
    raise SystemExit(f'official tree failed, see {attempt}/decode.log')
official, = (attempt/'decode').rglob('all_session_wer.csv')
ours, = (production/'decode').rglob('all_session_wer.csv')


def table(path):
    with path.open() as stream:
        return {row['session_id']: row for row in csv.DictReader(stream)}


a, b = table(official), table(ours)
assert set(a) <= set(b) and len(a) == count
keys = [k for k in next(iter(a.values())) if k.startswith(('tcp_', 'cp_')) and not k.endswith(('assignment', '_json'))]
different = sorted(s for s in a if any(a[s][k] != b[s][k] for k in keys))
files = same = 0
first = None
for session in a:
    for name in ('tcp_wer_hyp.json', 'ref.json'):
        x, y = (official.parent/'wer'/session/name).read_bytes(), (ours.parent/'wer'/session/name).read_bytes()
        files += 1
        same += x == y
        if x != y and first is None:
            first = dict(session=session, file=name)
result = dict(
    name=args.name, production_run=args.run, group=args.group, recordings=count, evaluation_speakers=total,
    whole_group=bool(args.whole) and count == len(inputs), group_recordings=len(inputs), official_env=OFFICIAL_ENV,
    official_python=command[0], official_attempt=str(attempt), official_log=str(attempt/'decode.log'),
    production_attempt=str(production), started_unix=started_unix,
    diarization_conditioned=diarization is not None, official_tree=str(pristine.relative_to(root)),
    official_commit='4f100c039dd14e4a329afb9e5159eba70bd634aa', official_tree_files_equal_commit_blobs=len(tree.splitlines()),
    official_command=command, production_source=json.loads((production/'decode/runtime.json').read_bytes()).get('source'),
    reused_attempt=args.reuse,
    sessions_with_different_error_counts=different, byte_identical_hypothesis_and_reference_files=[same, files],
    first_difference=first,
    tcp_errors=dict(official=sum(int(float(r['tcp_errors'])) for r in a.values()), production=sum(int(float(b[s]['tcp_errors'])) for s in a)),
    tcp_length=dict(official=sum(int(float(r['tcp_length'])) for r in a.values()), production=sum(int(float(b[s]['tcp_length'])) for s in a)),
    official_all_session_wer_sha256=hashlib.sha256(official.read_bytes()).hexdigest(),
    tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(base/f'evidence/inputs/dicow-official-tree-{args.name}.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
print(json.dumps({k: result[k] for k in ('name', 'recordings', 'evaluation_speakers', 'sessions_with_different_error_counts',
                                         'byte_identical_hypothesis_and_reference_files', 'tcp_errors', 'tcp_length')}))
