"""PROTOCOL.md "Community-1 AliMeeting single-meeting sensitivity control": does one PCM16 unit of dither change the cluster count?

    .artifacts/env/community/bin/python tools/community_ali_perturbation.py <output folder> <seed or 'none'> [...]
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
uri = 'R8004_M8006_MS805'
source = root / 'data/alimeeting/far' / (uri + '.flac')
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))

from pyannote.audio import Pipeline
from pyannote.audio.core.task import Problem, Resolution, Specifications
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate

with torch.serialization.safe_globals([Problem, Resolution, Specifications]):
    pipeline = Pipeline.from_pretrained(root / 'models/community')
recipe = root / 'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AliMeeting'
reference = Annotation(uri=uri)
for index, line in enumerate((recipe / 'rttm').read_text().splitlines()):
    part = line.split()
    if part[1] == uri:
        reference[Segment(float(part[3]), float(part[3]) + float(part[4])), index] = part[7]
start, end = next((float(p[2]), float(p[3])) for p in map(str.split, (recipe / 'all.uem').read_text().splitlines()) if p[0] == uri)
pcm, rate = sf.read(source, dtype='int16')
assert pcm.ndim == 1 and rate == 16000
scratch = Path('/dev/shm/night-ali-perturbation')
scratch.mkdir(exist_ok=True)
for name in sys.argv[2:]:
    target = out / f'{uri}.seed-{name}.json'
    if target.is_file():
        continue
    if name == 'none':
        audio, changed = pcm, 0
    else:
        rng = np.random.default_rng(int(name))
        dither = rng.integers(0, 2, pcm.shape, dtype=np.int32) + rng.integers(0, 2, pcm.shape, dtype=np.int32) - 1
        audio = np.clip(pcm.astype(np.int32) + dither, -32768, 32767).astype(np.int16)
        changed = int(np.count_nonzero(audio != pcm))
    wav = scratch / f'{uri}.seed-{name}.wav'
    sf.write(wav, audio, rate, subtype='PCM_16')
    hypothesis = pipeline(str(wav)).speaker_diarization
    wav.unlink()
    rttm = out / f'{uri}.seed-{name}.rttm'
    with rttm.open('w') as stream:
        hypothesis.write_rttm(stream)
    parts = DiarizationErrorRate(collar=0.0, skip_overlap=False)(reference, hypothesis, uem=Timeline([Segment(start, end)]), detailed=True)
    result = dict(seed=name, device='cpu', threads=torch.get_num_threads(), torch=torch.__version__, changed_samples=changed,
                  input_sha256=hashlib.sha256(audio.tobytes()).hexdigest(), rttm_sha256=hashlib.sha256(rttm.read_bytes()).hexdigest(),
                  speakers=len(hypothesis.labels()), reference_speakers=len(reference.labels()),
                  DER_percent=100 * parts['diarization error rate'], reference_seconds=parts['total'],
                  missed_seconds=parts['missed detection'], false_alarm_seconds=parts['false alarm'], confusion_seconds=parts['confusion'])
    target.write_text(json.dumps(result, indent=2) + '\n')
    print(result, flush=True)
