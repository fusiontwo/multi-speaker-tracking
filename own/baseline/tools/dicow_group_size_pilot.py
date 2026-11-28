"""Does the number of recordings decoded per process change DiCoW's speaker batches or tokens?

    python3 tools/dicow_group_size_pilot.py

Decodes LibriSpeechMix 2-speaker recordings 256-511 (oracle turns) in ONE process of the first installation, with the
production launcher and settings, and compares every native speaker batch (input tensor hashes, generation settings, decoded
tokens, labels) with the eight stored 32-recording groups of the scored run dicow-lsmix-2-oracle-ctc-native.
Takes one GPU lease for about two minutes.  Writes evidence/inputs/dicow-group-size-pilot.json.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
sys.path.insert(0, str(base/'tools'))
from dicow_runs import reference_path
from native_speaker_batches import native_batches

START, COUNT = 256, 256
stored = root/'outputs/dicow-lsmix-2-oracle-ctc-native'
# DICOW_PILOT_NAME: a new folder (and evidence name) for a fresh repeat, e.g. by tools/fresh_sample_check.py
pilot = root/'outputs'/os.environ.get('DICOW_PILOT_NAME', 'dicow-group-size-pilot')
reference = reference_path('librispeechmix/librispeechmix_cutset_test-clean-2mix')
with gzip.open(reference, 'rt') as stream:
    rows = [json.loads(line) for line in stream]
assert native_batches(rows, 32)[START//32:(START+COUNT)//32] == [(i, i+32) for i in range(START, START+COUNT, 32)]
rows = rows[START:START+COUNT]
assert native_batches(rows, COUNT) == [(0, COUNT)]
group = pilot/'group-00000'
attempt = group/'attempt-001'
if not (attempt/'completed.json').is_file():
    attempt.mkdir(parents=True)
    cut = attempt/'reference.jsonl.gz'
    with gzip.open(cut, 'wt') as stream:
        for row in rows:
            stream.write(json.dumps(row)+'\n')
    first = json.loads((stored/f'group-{START:05d}/speaker-batches/identity.json').read_bytes())['runtime']
    assert first['source'].endswith('ts-asr-cuda-ctc') and 'feature_cache_sha256' in first
    env = dict(os.environ, DICOW_PYTHON=first['python'], DICOW_COMPACT_CTC='1', DICOW_CUDA_CTC='1', DICOW_CACHE_CUT_FEATURES='1',
               DICOW_BATCH_CHECKPOINTS=str(group/'speaker-batches'), DICOW_CUDA_MEMORY_FRACTION='0.4',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1')
    with (attempt/'decode.log').open('x') as log:
        subprocess.run(['flock', str(root/'large-gpu.lock'), 'bash', str(base/'recipes/dicow_paper.sh'), str(cut), str(attempt/'decode')],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    (attempt/'completed.json').write_text('{}\n')


def batch(folder, index):
    meta = json.loads((folder/f'{index:05d}.json').read_bytes())
    data = folder/f'{index:05d}.npz'
    assert hashlib.sha256(data.read_bytes()).hexdigest() == meta['sha256']
    with np.load(data, allow_pickle=False) as arrays:
        return meta['request'], {k: arrays[k] for k in ('tokens', 'labels')}


same_inputs = same_generation = same_tokens = same_labels = 0
different = []
for index in range(COUNT):
    request, arrays = batch(group/'speaker-batches', index)
    old_request, old_arrays = batch(stored/f'group-{START+32*(index//32):05d}/speaker-batches', index % 32)
    checks = (request['inputs'] == old_request['inputs'], request['generation'] == old_request['generation'],
              np.array_equal(arrays['tokens'], old_arrays['tokens']), np.array_equal(arrays['labels'], old_arrays['labels']))
    same_inputs += checks[0]
    same_generation += checks[1]
    same_tokens += checks[2]
    same_labels += checks[3]
    if not all(checks):
        different.append(index)
identity = {k: json.loads((f/'speaker-batches/identity.json').read_bytes()) for k, f in (('pilot', group), ('stored', stored/f'group-{START:05d}'))}
drop = lambda d: {k: v for k, v in d.items() if k != 'configuration'}
result = dict(first_recording=START, recordings=COUNT, speaker_batches=COUNT, stored_run=stored.name, stored_group_size=32, pilot_group_size=COUNT,
              same_input_tensor_hashes=same_inputs, same_generation_settings=same_generation, same_tokens=same_tokens,
              same_labels=same_labels, different_batches=different, runtime_equal=drop(identity['pilot']) == drop(identity['stored']),
              memory=json.loads((attempt/'decode/cuda-memory.json').read_bytes()),
              reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
              tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(base/'evidence/inputs'/f"{os.environ.get('DICOW_PILOT_NAME', 'dicow-group-size-pilot')}.json").write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
print(json.dumps(result, indent=1))
