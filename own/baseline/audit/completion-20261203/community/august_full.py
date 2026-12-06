"""Evaluate the public August pipeline on the frozen MSDWild split, with per-file resume."""
from contextlib import ExitStack
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch
import torchaudio
from pyannote.audio import Pipeline
from pyannote.audio.core.task import Problem, Resolution, Specifications
from pyannote.core import SlidingWindow, SlidingWindowFeature
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ART = (ROOT / '.artifacts').resolve()
BASE = ART / 'outputs/community-benchmark-msdwild'
DATA = ART / 'data/msdwild/raw_wav'
OUT = ART / 'outputs/community-published-msdwild-20261203/august'
sys.path.insert(0, str(ROOT / 'audit/reaudit-verdicts'))
from own_der import file_components, read_rttm
KEYS = {'total': 'total', 'miss': 'missed detection', 'fa': 'false alarm', 'conf': 'confusion'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def store(path, value):
    temp = path.with_suffix('.pending')
    with temp.open('w') as stream:
        json.dump(value, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def cached_stage(folder, info, key):
    with np.load(folder / (key + '.npz')) as z:
        array = z['data']
    assert hashlib.sha256(array.tobytes()).hexdigest() == info['stages'][key]['sha256']
    return array


def main():
    torch.set_num_threads(2)
    assert not torch.cuda.is_available() and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    parts = read(HERE / 'assignment.json')['rows']
    assert any(r['different_frames_after_global_mapping'] for r in parts.values())
    OUT.mkdir(exist_ok=True)
    cached = {uid: next((OUT.parent/'vbx'/f'{uid}-august-0').glob('*/vbx.json')).parent for uid in parts}
    cached['01226'] = ART / 'outputs/community-first-score-01226-cpu-history'
    modules = read(cached['01226']/'recordings.json')['source_files']
    for rel, row in modules.items():
        origin = inspect.getfile(importlib.import_module('pyannote.audio.' + rel[:-3].replace('/', '.')))
        assert row['revision'] == '365704d3364f2d71e9b1aced6cca4ddbea6d3e6c'
        assert sha(Path(origin)) == row['sha256']
    with torch.serialization.safe_globals([Problem, Resolution, Specifications]):
        model = Pipeline.from_pretrained(ART / 'models/community')
    uem = load_uem(BASE/'protocol/test.uem')
    roster = {r['uri']: r for r in read(BASE/'recordings.json')}
    assert set(uem) == set(roster) == set((BASE/'protocol/test.lst').read_text().splitlines()) and len(roster) == 490
    weights = {str(p.relative_to(ART/'models/community')):sha(p) for p in (ART/'models/community').rglob('*')
               if p.is_file() and p.suffix in ('.bin','.yaml','.npz','.safetensors')}
    bind = dict(driver=sha(Path(__file__)), registration=sha(HERE/'august-full-registration.md'),
                source={k:v['sha256'] for k,v in modules.items()}, weights=weights, environment=sys.executable,
                manifest=sha(BASE/'recordings.json'), uem=sha(BASE/'protocol/test.uem'), device='cpu')
    binding = hashlib.sha256(json.dumps(bind,sort_keys=True).encode()).hexdigest()
    signature = OUT/'run.json'
    if signature.exists():
        assert read(signature) == bind
    else:
        store(signature, bind)
    metric = DiarizationErrorRate(collar=0, skip_overlap=False)
    rows = {}
    for uid in sorted(roster, key=lambda u: (u not in cached, uem[u].duration(), u)):
        receipt = OUT/(uid+'.json')
        if receipt.exists():
            row = read(receipt)
            assert row['binding'] == binding and row['uri'] == uid
        else:
            start = time.monotonic()
            wav = DATA/(uid+'.wav')
            truth = BASE/'protocol/truth'/(uid+'.rttm')
            assert sha(wav) == roster[uid]['input_sha256'] and sha(truth) == roster[uid]['reference_sha256']
            signal, rate = torchaudio.load(wav)
            assert rate == 16000 and signal.shape[0] == 1
            with ExitStack() as stack:
                if uid in cached:
                    origin = cached[uid]
                    info = read(origin/'recordings.json')
                    assert info['raw_sha256'] == roster[uid]['input_sha256'] and info['source_files'] == modules
                    window = SlidingWindow(duration=model._segmentation.duration, step=model._segmentation.step)
                    seg = SlidingWindowFeature(cached_stage(origin,info,'segmentation'),window)
                    stack.enter_context(patch.object(model,'get_segmentations',return_value=seg))
                    stack.enter_context(patch.object(model,'get_embeddings',return_value=cached_stage(origin,info,'embeddings')))
                hyp = model({'uri':uid,'waveform':signal,'sample_rate':rate})
            turns = [[s.start,s.end,str(t),k] for s,t,k in hyp.itertracks(yield_label=True)]
            rttm = hashlib.sha256(hyp.to_rttm().encode()).hexdigest()
            if uid in cached:
                assert rttm == info['output_sha256']
            ref = load_rttm(truth)[uid]
            components = metric.compute_components(ref, hyp, uem=uem[uid])
            independent = file_components(read_rttm(truth,uid),[(k,a,b) for a,b,_,k in turns],
                                          [(s.start,s.end) for s in uem[uid]])
            row = dict(uri=uid,binding=binding,segments=turns,source_sha256=roster[uid]['input_sha256'],
                       reference_sha256=roster[uid]['reference_sha256'],rttm_sha256=rttm,
                       origin=str(cached[uid]) if uid in cached else 'native CPU waveform',
                       components=components,independent=independent,elapsed=time.monotonic()-start)
            store(receipt,row)
        rows[uid] = row
        if len(rows) % 25 == 0:
            print(f'{len(rows)}/490', flush=True)
        if sum(r['elapsed'] for r in rows.values()) > 8*3600:
            raise RuntimeError('registered eight-hour worker budget exhausted')
    sums = {k:sum(r['components'][k] for r in rows.values()) for k in KEYS.values()}
    independent = {k:sum(r['independent'][k] for r in rows.values()) for k in KEYS}
    mismatch = [u for u,r in rows.items() if any(abs(r['components'][b]-r['independent'][a])>1e-6 for a,b in KEYS.items())]
    den = sums['total']
    store(HERE/'august-full.json',dict(binding=binding,recordings=len(rows),reused=len(cached),native=sums,
          DER=100*sum(sums[KEYS[k]] for k in ('miss','fa','conf'))/den,independent=independent,
          disagreement=mismatch,receipts=str(OUT),strict_change=False))


if __name__ == '__main__':
    main()
