"""DiariZen AISHELL-4: how much the README's clock-seeded SoX conversion alone moves the result (PROTOCOL.md
"DiariZen AISHELL-4 dither repetition").

    <env/diarizen-gpu python> tools/diarizen_dither_repetition.py [--draws 8]

For the meeting whose speaker count changes between conversions (L_R004S02C01), the README command
`sox in.wav -c 1 out.wav` is executed DRAWS times exactly as recipes/ami.py does (same SoX binary, same decoded 8-channel
input), giving DRAWS mono inputs whose only difference is the dither.  Each is diarized with the scored configuration of both
checkpoints (recipes/ami.py pipeline, batch 4, GPU), and one input is diarized twice to show the pipeline itself is
repeatable.  Corpus DER for every draw is computed with the official dscore, the other 19 meetings taken unchanged from the
first scored run.  No draw is selected; all are reported.  Writes evidence/inputs/diarizen-aishell4-dither-repetition.json.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf
import torch

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
sys.path.insert(0, str(root/'src/diarizen'))
URI = 'L_R004S02C01'
parser = argparse.ArgumentParser()
parser.add_argument('--draws', type=int, default=8)
args = parser.parse_args()
work = root/'outputs/diarizen-aishell4-dither-repetition'
work.mkdir(exist_ok=True)
raw = root/'data/aishell4/test/wav'/f'{URI}.flac'
sox = shutil.which('sox') or str(root/'tools/sox/usr/bin/sox')
env = dict(os.environ)
if sox == str(root/'tools/sox/usr/bin/sox'):
    env['LD_LIBRARY_PATH'] = str(root/'tools/sox/usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH', '')
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

draws = []
with tempfile.TemporaryDirectory() as tmp:
    original = Path(tmp)/'original.wav'
    with sf.SoundFile(raw) as src, sf.SoundFile(original, 'w', 16000, 8, subtype='PCM_16') as out:
        for block in src.blocks(blocksize=65536, dtype='int16'):
            out.write(block)
    for k in range(args.draws):
        mono = work/f'draw-{k:02d}.wav'
        if not mono.is_file():
            subprocess.run([sox, str(original), '-c', '1', str(mono)], env=env, check=True)  # README.md:59, clock-seeded dither
        draws.append(dict(draw=k, wav=str(mono), wav_sha256=sha(mono)))
assert len({d['wav_sha256'] for d in draws}) == len(draws), 'two conversions gave the same PCM'

from diarizen.pipelines.inference import DiariZenPipeline
from pyannote.audio.core.task import Problem, Resolution, Specifications
import toml

if fraction := os.environ.get('DIARIZEN_CUDA_MEMORY_FRACTION'):
    torch.cuda.set_per_process_memory_fraction(float(fraction))
reference = root/'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AISHELL4/rttm'
results = {}
for model, scored in (('diarizen', 'diarizen-aishell4-sox'), ('diarizen-v2', 'diarizen-v2-aishell4-sox')):
    options = toml.load(root/'models'/model/'config.toml')
    options['inference']['args']['batch_size'] = 4  # the scored configuration (recipes/ami.py --diarizen-batch 4)
    with torch.serialization.safe_globals([Problem, Resolution, Specifications, torch.torch_version.TorchVersion]):
        pipeline = DiariZenPipeline(root/'models'/model, str(root/'models/embedding/pytorch_model.bin'), config_parse=options)
    others = [p for p in sorted((root/'outputs'/scored).glob('*.rttm')) if p.stem != URI]
    assert len(others) == 19
    rows = []
    for d in draws + [dict(draws[0], draw='repeat-of-00')]:
        label = d['draw'] if isinstance(d['draw'], str) else 'draw-%02d' % d['draw']
        out = work/f'{model}-{label}.rttm'
        if not out.is_file():
            annotation = pipeline(d['wav'], sess_name=URI)
            annotation.uri = URI
            with out.open('w') as stream:
                annotation.write_rttm(stream)
        text = subprocess.check_output([sys.executable, str(root/'src/diarizen/dscore/score.py'), '-r', str(reference), '-s', str(out), *map(str, others),
                                        '--collar', '0'], text=True, stderr=subprocess.DEVNULL)
        meeting = float(re.search(rf'^{URI}\s+([\d.]+)', text, re.M)[1])
        corpus = float(re.search(r'^\*+ OVERALL \*+\s+([\d.]+)', text, re.M)[1])
        rows.append(dict(draw=d['draw'], wav_sha256=d['wav_sha256'], rttm_sha256=sha(out), speakers=len({l.split()[7] for l in out.read_text().splitlines()}),
                         meeting_DER_percent=meeting, corpus_DER_percent=corpus))
        print(model, rows[-1], flush=True)
    published = {'diarizen': 9.8, 'diarizen-v2': 10.1}[model]
    drawn = [r for r in rows if not isinstance(r['draw'], str)]
    results[model] = dict(scored_run=scored, published=published, draws=rows,
                          repeat_identical=rows[-1]['rttm_sha256'] == rows[0]['rttm_sha256'],
                          inside_tolerance=sum(abs(r['corpus_DER_percent']-published) <= 0.10 for r in drawn), draws_total=len(drawn),
                          speaker_counts=sorted({r['speakers'] for r in drawn}))
    del pipeline
    torch.cuda.empty_cache()
result = dict(uri=URI, command=['sox', 'original.wav', '-c', '1', 'mono.wav'], sox=sox, source_sha256=sha(raw), draws=len(draws),
              device=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu', torch=torch.__version__, models=results,
              note='the other 19 meetings are taken from the first scored run of each checkpoint; no draw is selected',
              tool_sha256=sha(__file__))
(base/'evidence/inputs/diarizen-aishell4-dither-repetition.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
for model, r in results.items():
    print(model, 'repeat identical', r['repeat_identical'], 'speaker counts', r['speaker_counts'], 'inside tolerance', f"{r['inside_tolerance']}/{r['draws_total']}")
