"""DiariZen: the README call at the official batch size against the stored output of our driver, same input samples.

    <env>/bin/python tools/diarizen_official_call_check.py RUN URI [RUN URI ...]

For each stored run folder (for example diarizen-aishell4-sox) and recording, the stored lossless mono input is decoded to
a 16-bit WAV with identical samples and passed to the README code unchanged:
    DiariZenPipeline.from_pretrained("BUT-FIT/diarizen-wavlm-large-s80-md", cache_dir=<hub>)(wav, sess_name=uri)
(hub configuration untouched: batch 32; our driver overrides the batch to 4).  The resulting RTTM is compared byte for byte
with the RTTM the run stored.  This separates the driver (batch size, constructor path, FLAC input) from the input samples.
Writes evidence/inputs/diarizen-official-call-check.json.
"""
import hashlib
import json
import os
from pathlib import Path
import time
import sys
import tempfile

import soundfile as sf
import torch

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
pairs = list(zip(sys.argv[1::2], sys.argv[2::2]))
TOOL_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()  # the version that runs, read at start
INVOCATION = f'{os.getpid()}-{time.time():.0f}'
assert pairs and len(sys.argv) % 2 == 1
from diarizen.pipelines.inference import DiariZenPipeline
from pyannote.audio.core.task import Problem, Resolution, Specifications

if fraction := __import__('os').environ.get('DIARIZEN_CUDA_MEMORY_FRACTION'):
    torch.cuda.set_per_process_memory_fraction(float(fraction))
repositories = {'diarizen': 'BUT-FIT/diarizen-wavlm-large-s80-md', 'diarizen-v2': 'BUT-FIT/diarizen-wavlm-large-s80-md-v2'}
pipelines = {}
rows = []
def write(rows):
    result = dict(python=sys.executable, torch=torch.__version__, device=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',
                  call='DiariZenPipeline.from_pretrained(repo_id, cache_dir=hub)(wav, sess_name=uri)  # README.md:30-53', rows=rows,
                  tool_sha256=TOOL_SHA256, invocation=INVOCATION, allocator=os.environ.get('PYTORCH_CUDA_ALLOC_CONF'))
    target = base/'evidence/inputs/diarizen-official-call-check.json'
    previous = [r for r in (json.loads(target.read_bytes())['runs'] if target.is_file() else []) if r.get('invocation') != INVOCATION]
    target.write_text(json.dumps(dict(runs=previous+[result]), indent=2, sort_keys=True)+'\n')


for run, uri in pairs:
    folder = root/'outputs'/run
    stored_command = json.loads((folder/'command.json').read_bytes()) if (folder/'command.json').is_file() else None
    # diarizen-gpu-batch4-sdm (the scored s80 AMI SDM run) predates command.json: checkpoint and channel from its name
    model = stored_command[2] if stored_command else ('diarizen-v2' if run.startswith('diarizen-v2') else 'diarizen')
    if model not in pipelines:
        with torch.serialization.safe_globals([Problem, Resolution, Specifications, torch.torch_version.TorchVersion]):
            pipelines[model] = DiariZenPipeline.from_pretrained(repositories[model], cache_dir=str(root/'hub'))
        if batch := __import__('os').environ.get('DIARIZEN_BATCH'):  # batch-size control, as config.toml batch_size does
            pipelines[model]._segmentation.batch_size = int(batch)  # (inference.py:55-56 sets both from one value)
            if __import__('os').environ.get('DIARIZEN_BATCH_SEGMENTATION_ONLY') != '1':
                pipelines[model].embedding_batch_size = int(batch)
    record, = [r for r in json.loads((folder/'recordings.json').read_bytes()) if r['uri'] == uri]
    stored = folder/f'{uri}.rttm'
    assert hashlib.sha256(stored.read_bytes()).hexdigest() == record['output_sha256']
    source = (folder/f'{uri}.flac').resolve()
    if not source.is_file():  # AMI runs read the corpus file directly (recipes/ami.py)
        channel = stored_command[3] if stored_command else run.rsplit('-', 1)[-1]
        row, = [r for r in json.loads((root/'data/ami/manifest.json').read_bytes()) if r['channel'] == channel and r['session'] == uri]
        source = (root/'data/ami'/row['file']).resolve()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == record['input_sha256']
    samples, rate = sf.read(source, dtype='int16')
    assert rate == 16000
    if samples.ndim == 2:  # the official call keeps channel 0 (inference.py: waveform[0])
        samples = samples[:, 0]
    with tempfile.TemporaryDirectory() as scratch:
        wav = Path(scratch)/f'{uri}.wav'
        sf.write(wav, samples, rate, subtype='PCM_16')
        again, _ = sf.read(wav, dtype='int16')
        assert (again == samples).all()
        annotation = pipelines[model](str(wav), sess_name=uri)
        out = Path(scratch)/'official.rttm'
        with out.open('w') as stream:
            annotation.write_rttm(stream)
        official = out.read_bytes()
    batch = pipelines[model]._segmentation.batch_size if hasattr(pipelines[model], '_segmentation') else None
    kept = root/'outputs/diarizen-official-call'/f"batch{batch}-{'cuda' if torch.cuda.is_available() else 'cpu'}"/f'{run}__{uri}.rttm'
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_bytes(official)  # kept for scoring: on GPU the pipeline is not bit-repeatable, so bytes alone do not decide
    rows.append(dict(run=run, uri=uri, model=model, input_sha256=record['input_sha256'], device=str(pipelines[model].device) if hasattr(pipelines[model], 'device') else None,
                     allocator=__import__('os').environ.get('PYTORCH_CUDA_ALLOC_CONF'),
                     pcm_sha256=hashlib.sha256(samples.astype('<i2').tobytes()).hexdigest(),
                     official_call_batch_size=batch, official_call_embedding_batch_size=getattr(pipelines[model], 'embedding_batch_size', None),
                     official_call_speakers=len(annotation.labels()),
                     official_call_rttm_sha256=hashlib.sha256(official).hexdigest(), stored_rttm_sha256=record['output_sha256'],
                     rttm_byte_identical=official == stored.read_bytes(), stored_lines=len(stored.read_bytes().splitlines()), kept_rttm=str(kept),
                     official_lines=len(official.splitlines())))
    print(json.dumps(rows[-1]), flush=True)
    write(rows)

