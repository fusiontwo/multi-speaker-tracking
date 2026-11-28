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
parser.add_argument('group')
parser.add_argument('--first', type=int, default=32)
parser.add_argument('--reuse', help='compare a finished official attempt (e.g. attempt-001) of this NAME instead of decoding again')
args = parser.parse_args()
pristine = root/'src/ts-asr-pristine-4f100c039dd1'
tree = subprocess.check_output(['git', '-C', str(root/'src/ts-asr'), 'ls-tree', '-r', '4f100c039dd14e4a329afb9e5159eba70bd634aa'], text=True)
for line in tree.splitlines():  # every file of the export equals the commit's blob
    mode, kind, blob, path = line.split(None, 3)
    data = (pristine/path).read_bytes()
    assert hashlib.sha1(b'blob %d\0' % len(data)+data).hexdigest() == blob, path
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
    if count >= args.first and total % 2 == 0:
        break
assert total % 2 == 0
out = root/'outputs'/f'dicow-official-tree-{args.name}'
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
command = [str(root/'env'/os.environ.get('DICOW_OFFICIAL_ENV', 'dicow-paper')/'bin/python'), str(pristine/'src/main.py'),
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
if args.reuse:
    done = subprocess.CompletedProcess(command, 0)
else:
    with (attempt/'decode.log').open('x') as log:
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
