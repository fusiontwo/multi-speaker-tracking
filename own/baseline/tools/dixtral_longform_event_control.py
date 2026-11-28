"""Decode single Dixtral long-form cuts again in the earlier runtime and from dithered audio (PROTOCOL.md early-stop control).

    python -u tools/dixtral_longform_event_control.py ami-sdm sdm_IS1009b-9-2 sdm_ES2004c-6-0

Uses recipes/dixtral_asr.sh unchanged (released code, configuration and weights; each cut's native speaker batches).
Each decode takes the large-GPU lock for its own duration.  Dithered audio lives on the memory disk while it is decoded.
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
import sys
import wave

import numpy as np

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dixtral_asr_runs import datasets

key, sessions = sys.argv[1], sys.argv[2:]
protocol = json.loads((base/'evidence/inputs/dixtral-asr-protocol.json').read_bytes())['table_3'][datasets[key]]
manifest = root/'data/manifests'/protocol['manifest']
out = root/'outputs'/f'dixtral-{key}-event-control'
out.mkdir(exist_ok=True)
scratch = Path('/dev/shm')/f'dixtral-event-control-{os.getuid()}'
scratch.mkdir(exist_ok=True)
pinned = Path('/dev/shm')/f'dixtral-torch210-{os.getuid()}'/'venv/bin/python'
earlier = root/'env/dixtral-gpu/bin/python'


def sha(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


assert sha(manifest) == protocol['cutset_sha256']
with gzip.open(manifest, 'rt') as stream:
    cuts = {c['recording']['id']: c for c in map(json.loads, stream)}


def words_per_speaker(path):
    words = collections.Counter()
    for turn in json.loads(path.read_text()):
        words[turn['speaker']] += len(turn['words'].split())
    return dict(words)


def decode(session, name, python, row):
    folder = out/session/name
    if (folder/'result.json').is_file():
        return json.loads((folder/'result.json').read_text())
    folder.mkdir(parents=True, exist_ok=True)
    attempt = folder/f"attempt-{len(list(folder.glob('attempt-*')))+1:03d}"
    attempt.mkdir()
    reference = attempt/'reference.jsonl.gz'
    with gzip.open(reference, 'wt') as stream:
        stream.write(json.dumps(row)+'\n')
    env = dict(os.environ, DIXTRAL_PYTHON=str(python), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    audio = row['recording']['sources'][0]['source']
    audio_hash = sha(audio)
    with (root/'large-gpu.lock').open('a') as gpu, (attempt/'decode.log').open('x') as log:
        fcntl.flock(gpu, fcntl.LOCK_EX)
        subprocess.run(['bash', str(base/'recipes/dixtral_asr.sh'), str(reference), str(attempt)], env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    scored = attempt/'decode/test_reference/0'
    with (scored/'all_session_wer.csv').open() as stream:
        score, = list(csv.DictReader(stream))
    assert score['session_id'] == session
    runtime = json.loads((attempt/'runtime.json').read_text())
    result = dict(run=name, attempt=str(attempt.relative_to(root)), python=runtime['python'], torch=runtime['packages']['torch'],
                  code=runtime['code'], checkpoint=runtime['checkpoint'], audio=audio, audio_sha256=audio_hash,
                  hypothesis_words=words_per_speaker(scored/'wer'/session/'tcp_wer_hyp.json'),
                  reference_words=words_per_speaker(scored/'wer'/session/'ref.json'),
                  **{k: int(float(score[k])) for k in ('cp_errors', 'cp_length', 'cp_insertions', 'cp_deletions', 'cp_substitutions')},
                  hypothesis_sha256=sha(scored/'wer'/session/'tcp_wer_hyp.json'))
    (folder/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def dithered(session, seed):
    cut = cuts[session]
    source, = cut['recording']['sources']
    assert source['type'] == 'file'
    target = scratch/f'{session}-seed-{seed}.wav'
    with wave.open(source['source'], 'rb') as stream:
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


scored_run = root/'outputs'/f'dixtral-asr-torch210-{key}-primary'
summary = dict(dataset=datasets[key], manifest_sha256=protocol['cutset_sha256'], sessions={})
for session in sessions:
    original = cuts[session]['recording']['sources'][0]['source']
    first, = list(scored_run.glob(f'group-*/attempt-*/decode/test_reference/0/wer/{session}/tcp_wer_hyp.json'))
    controls = [decode(session, 'earlier-installation-unchanged-audio', earlier, cuts[session])]
    print(json.dumps(controls[-1]), flush=True)
    for seed in range(4):
        name = f'pinned-dither-seed-{seed}'
        if (out/session/name/'result.json').is_file():
            result = json.loads((out/session/name/'result.json').read_text())
        else:
            row, changed, total = dithered(session, seed)
            result = decode(session, name, pinned, row)
            result.update(seed=seed, samples_changed=changed, samples=total)
            (out/session/name/'result.json').write_text(json.dumps(result, indent=2)+'\n')
            Path(row['recording']['sources'][0]['source']).unlink()  # reproducible from the seed; its hash is recorded
        controls.append(result)
        print(json.dumps(result), flush=True)
    summary['sessions'][session] = dict(original_audio=original, original_audio_sha256=sha(original),
        scored_run=dict(attempt=str(first.relative_to(root)), hypothesis_words=words_per_speaker(first),
                        reference_words=words_per_speaker(first.with_name('ref.json')), hypothesis_sha256=sha(first)),
        controls=controls)
    (base/'evidence/inputs'/f'dixtral-{key}-event-control.json').write_text(json.dumps(summary, indent=2)+'\n')
print('wrote', f'evidence/inputs/dixtral-{key}-event-control.json', flush=True)
