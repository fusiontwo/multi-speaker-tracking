"""PROTOCOL.md "Nemotron AMI SDM sensitivity control": one PCM16 unit of dither on the 16 AMI SDM test meetings.

    python -u tools/nemo_dither_sensitivity.py 0 1 2 3 4 5 6 7
Each seed takes the large GPU lease for about a minute.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
python = root/'env/nemotron/bin/python'
script = root/'src/nemotron/examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py'
rows = [r for r in json.loads((root/'data/ami/manifest.json').read_text()) if r['channel'] == 'sdm']
assert len(rows) == 16
scored = json.loads((root/'outputs/nemo-sdm-tiled/command.json').read_text())
settings = [a for a in scored[2:] if not a.startswith(('dataset_manifest=', 'out_rttm_dir=', 'out_preds_tensors='))]
assert 'chunk_len=340' in settings and 'precision=bf16' in settings and 'batch_size=32' in settings
target = root/'outputs/nemo-sdm-30.4-dither'
target.mkdir(exist_ok=True)
for name in sys.argv[1:]:
    out = target/f'seed-{name}'
    if (out/'score.json').is_file():
        continue
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    scratch = Path('/dev/shm/night-nemo-dither')/f'seed-{name}'
    scratch.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(name))
    inputs = {}
    with (out/'audio.jsonl').open('w') as manifest:
        for row in rows:
            pcm, rate = sf.read(root/'data/ami'/row['file'], dtype='int16')
            assert pcm.ndim == 1 and rate == 16000
            dither = rng.integers(0, 2, pcm.shape, dtype=np.int32) + rng.integers(0, 2, pcm.shape, dtype=np.int32) - 1
            audio = np.clip(pcm.astype(np.int32) + dither, -32768, 32767).astype(np.int16)
            wav = scratch/(row['session'] + '.wav')
            sf.write(wav, audio, rate, subtype='PCM_16')
            inputs[row['session']] = dict(source_sha256=row['sha256'], changed_samples=int(np.count_nonzero(audio != pcm)),
                                          pcm_sha256=hashlib.sha256(audio.tobytes()).hexdigest())
            manifest.write(json.dumps(dict(audio_filepath=str(wav), offset=0, duration=len(audio)/rate,
                                           rttm_filepath=str(root/'src/forced/AMI/test'/(row['session'] + '.rttm')), text='-', label='infer')) + '\n')
    command = [str(python), str(script), *settings, 'dataset_manifest=' + str(out/'audio.jsonl'), 'out_rttm_dir=' + str(out/'rttm')]
    (out/'command.json').write_text(json.dumps(command, indent=2) + '\n')
    with (out/'inference.log').open('w') as log:
        subprocess.run(['flock', str(root/'large-gpu.lock'), sys.executable, str(base/'recipes/scheduled_gpu.py'), *command],
                       cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True,
                       env=dict(os.environ, HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'))
    shutil.rmtree(scratch)
    text = (out/'inference.log').read_text()
    line = [l for l in text.splitlines() if '| FA:' in l and 'Spk. Count Acc.' in l][-1]
    values = dict(zip(('FA', 'MISS', 'CER', 'DER', 'SCA', 'MAE'), map(float, re.findall(r'[0-9]+\.[0-9]+', line))))
    wrong = {m.group(1): (int(m.group(2)), int(m.group(3))) for m in re.finditer(r'Wrong Spk\. Count with uniq_id: (\S+), Ref: (\d+), Hyp: (\d+)', text)}
    score = dict(seed=name, logged=values, wrong_speaker_counts=wrong, inputs=inputs,
                 rttm_sha256={p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((out/'rttm').glob('*.rttm'))})
    (out/'score.json').write_text(json.dumps(score, indent=1) + '\n')
    print(name, values, wrong, flush=True)
