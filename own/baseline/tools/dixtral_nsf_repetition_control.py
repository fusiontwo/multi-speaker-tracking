"""PROTOCOL.md "Dixtral NOTSOFAR-1 repetition control": decode one session again in another runtime and from dithered audio.

    python -u tools/dixtral_nsf_repetition_control.py

Uses recipes/dixtral_asr.sh unchanged (released code, configuration and weights; the session's native speaker batches).
Each decode takes the large-GPU lock for its own duration.
"""
import collections
import csv
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import wave

import numpy as np

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
SESSION = 'sdm_MTG_32069_sc_plaza_0'
manifest = root/'data/manifests/notsofar1/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset.jsonl.gz'
out = root/'outputs/dixtral-nsf-repetition-control'
out.mkdir(exist_ok=True)
pinned = Path('/dev/shm')/f'dixtral-torch210-{os.getuid()}'/'venv/bin/python'
earlier = root/'env/dixtral-gpu/bin/python'


def sha(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


with gzip.open(manifest, 'rt') as stream:
    cut, = [c for c in map(json.loads, stream) if c['recording']['id'] == SESSION]
source, = cut['recording']['sources']
original = Path(source['source'])
assert source['type'] == 'file' and original.is_file()


def decode(name, python, row):
    folder = out/name
    if (folder/'result.json').is_file():
        return json.loads((folder/'result.json').read_text())
    folder.mkdir(exist_ok=True)
    attempt = folder/f"attempt-{len(list(folder.glob('attempt-*')))+1:03d}"
    attempt.mkdir()
    reference = attempt/'reference.jsonl.gz'
    with gzip.open(reference, 'wt') as stream:
        stream.write(json.dumps(row)+'\n')
    env = dict(os.environ, DIXTRAL_PYTHON=str(python), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    with (root/'large-gpu.lock').open('a') as gpu, (attempt/'decode.log').open('x') as log:
        fcntl.flock(gpu, fcntl.LOCK_EX)
        subprocess.run(['bash', str(base/'recipes/dixtral_asr.sh'), str(reference), str(attempt)], env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    scored = attempt/'decode/test_reference/0'
    with (scored/'all_session_wer.csv').open() as stream:
        score, = list(csv.DictReader(stream))
    assert score['session_id'] == SESSION
    words = collections.Counter()
    for turn in json.loads((scored/'wer'/SESSION/'tcp_wer_hyp.json').read_text()):
        words[turn['speaker']] += len(turn['words'].split())
    reference_words = collections.Counter()
    for turn in json.loads((scored/'wer'/SESSION/'ref.json').read_text()):
        reference_words[turn['speaker']] += len(turn['words'].split())
    runtime = json.loads((attempt/'runtime.json').read_text())
    result = dict(run=name, attempt=str(attempt.relative_to(root)), python=runtime['python'], torch=runtime['packages']['torch'],
                  code=runtime['code'], checkpoint=runtime['checkpoint'], audio=row['recording']['sources'][0]['source'],
                  audio_sha256=sha(row['recording']['sources'][0]['source']),
                  hypothesis_words=dict(words), reference_words=dict(reference_words),
                  cp_errors=int(float(score['cp_errors'])), cp_length=int(float(score['cp_length'])),
                  cp_insertions=int(float(score['cp_insertions'])), cp_deletions=int(float(score['cp_deletions'])),
                  cp_substitutions=int(float(score['cp_substitutions'])),
                  hypothesis_sha256=sha(scored/'wer'/SESSION/'tcp_wer_hyp.json'))
    (folder/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def dithered(seed):
    target = out/f'dither-seed-{seed}.wav'
    with wave.open(str(original), 'rb') as stream:
        params = stream.getparams()
        assert params.sampwidth == 2 and params.comptype == 'NONE'
        pcm = np.frombuffer(stream.readframes(params.nframes), dtype='<i2')
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 2, pcm.shape)+rng.integers(0, 2, pcm.shape)-1
    changed = np.clip(pcm.astype(np.int64)+noise, -32768, 32767).astype('<i2')
    with wave.open(str(target), 'wb') as stream:
        stream.setparams(params)
        stream.writeframes(changed.tobytes())
    row = json.loads(json.dumps(cut))
    row['recording']['sources'][0]['source'] = str(target)
    return row, int(np.count_nonzero(changed != pcm)), int(pcm.size)


results = [decode('earlier-installation-unchanged-audio', earlier, cut)]
print(json.dumps(results[-1]), flush=True)
for seed in range(4):
    row, changed, total = dithered(seed)
    result = decode(f'pinned-dither-seed-{seed}', pinned, row)
    result.update(seed=seed, samples_changed=changed, samples=total)
    results.append(result)
    print(json.dumps(result), flush=True)
    Path(row['recording']['sources'][0]['source']).unlink()  # reproducible from the seed; the hash is recorded
first = root/'outputs/dixtral-asr-torch210-nsf-primary'
scored, = list(first.glob(f'group-*/attempt-*/decode/test_reference/0/wer/{SESSION}/tcp_wer_hyp.json'))
words = collections.Counter()
for turn in json.loads(scored.read_text()):
    words[turn['speaker']] += len(turn['words'].split())
summary = dict(session=SESSION, original_audio=str(original), original_audio_sha256=sha(original), manifest_sha256=sha(manifest),
               scored_run=dict(attempt=str(scored.relative_to(root)), hypothesis_words=dict(words), hypothesis_sha256=sha(scored)),
               controls=results)
(base/'evidence/inputs/dixtral-nsf-repetition-control.json').write_text(json.dumps(summary, indent=2)+'\n')
print('wrote evidence/inputs/dixtral-nsf-repetition-control.json', flush=True)
