"""Official release batch size on the same 48 s as the independent v2 environment audit."""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time

import numpy as np
import soundfile as sf
import torch
from diarizen.pipelines.inference import DiariZenPipeline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / '.artifacts'
prev = HERE / 'diag.ktRWQqhJ'
record = json.loads((prev / 'receipt.json').read_text())
side = sys.argv[1]
assert side in ('release', 'comparison')
version = {'release':'2.1.1', 'comparison':'2.8.'}[side]
assert torch.__version__.startswith(version)
out = HERE / (side+'-batch32.json')
assert not out.exists()
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
random.seed(1234)
np.random.seed(1234)
torch.manual_seed(1234)
safe = nullcontext()
if hasattr(torch.serialization,'safe_globals'):
    from pyannote.audio.core.task import Problem, Resolution, Specifications
    safe = torch.serialization.safe_globals([Problem, Resolution, Specifications, torch.torch_version.TorchVersion])
with safe:
    p = DiariZenPipeline(ROOT/'models/diarizen-v2', str(ROOT/'models/embedding/pytorch_model.bin'))
assert p._segmentation.batch_size == p.embedding_batch_size == 32
masks = {}
def observe(fn, name):
    def wrapped(*args, **kwargs):
        values = fn(*args, **kwargs)
        x = np.asarray(values if isinstance(values, np.ndarray) else values.data)
        masks[name] = dict(shape=x.shape, sha256=hashlib.sha256(x.tobytes()).hexdigest())
        return values
    return wrapped
object.__setattr__(p,'get_segmentations', observe(p.get_segmentations,'unfiltered_activity'))
object.__setattr__(p,'get_embeddings', observe(p.get_embeddings,'embeddings'))
with tempfile.TemporaryDirectory() as temp:
    wav = Path(temp) / 'meeting.wav'
    start, end = record['diagnostic_window_s']
    x, rate = sf.read(ROOT/record['source'],start=start*16000, stop=end*16000, dtype='int16')
    assert rate==16000 and hashlib.sha256((x.astype(np.float32)/32768).tobytes()).hexdigest()==record['runs'][0]['float32_wave_sha256']
    sf.write(wav,x,rate,subtype='PCM_16')
    started=time.monotonic()
    hyp=p(str(wav),sess_name=record['recording'])
    wall=time.monotonic()-started
    rttm=hyp.to_rttm().encode()
reference=(prev/(side+'.rttm')).read_bytes()
# The previous audit may use a window-specific URI. Compare only segment fields after normalizing the recording id.
def turns(raw):
    return [[v for i,v in enumerate(line.split()) if i!=1] for line in raw.splitlines()]
(HERE/(side+'-batch32.rttm')).write_bytes(rttm)
out.write_text(json.dumps(dict(torch=str(torch.__version__),batch=32,seconds=wall,activity=masks,
                    turns_equal_to_batch4=turns(reference)==turns(rttm),turns=len(rttm.splitlines()),
                    sha256=hashlib.sha256(rttm).hexdigest()),indent=2)+'\n')
