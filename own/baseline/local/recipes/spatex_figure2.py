"""Run the author's direction-cue experiment and preserve its multichannel predictions."""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
sys.path.insert(0, str(root/'src/spatex'))
from src.training import eval_doa_preservation as upstream

destination = Path(os.environ['SPATEX_WAVEFORMS'])
destination.mkdir(exist_ok=True, parents=True)
fraction = os.environ.get('SPATEX_CUDA_MEMORY_FRACTION')
if fraction:
    assert torch.cuda.is_available() and 0 < float(fraction) <= 1
    torch.cuda.set_per_process_memory_fraction(float(fraction))
estimate = upstream._source_estimate_row
receipts = {}
origin_file=os.getenv('SPATEX_RAW_RECEIPT')
saved_waveforms=json.loads(Path(origin_file).read_bytes())['files'] if origin_file else {}


def preserve(audio, mic_xyz, mic_mask, metadata, args, source_kind, activity_audio=None):
    result = estimate(audio, mic_xyz, mic_mask, metadata, args, source_kind, activity_audio=activity_audio)
    if source_kind == 'output':
        uid = str(metadata['sample_id'])
        assert uid.isdigit() and uid not in receipts and len(args.offsets) == 1
        samples = audio.detach().cpu().contiguous().numpy()
        assert samples.dtype == np.float32 and samples.shape[-1] == 16000 and np.isfinite(samples).all()
        target = destination/(uid+'.npz')
        if uid in saved_waveforms and target.exists():
            assert hashlib.sha256(target.read_bytes()).hexdigest()==saved_waveforms[uid]
            with np.load(target,allow_pickle=False) as existing:
                assert np.array_equal(existing['output'],samples) and np.array_equal(existing['mic_mask'],mic_mask.numpy())
        else:
            pending = target.with_suffix('.partial')
            with pending.open('wb') as stream:
                np.savez_compressed(stream, output=samples, mic_mask=mic_mask.numpy())
            pending.replace(target)
        receipts[uid] = dict(shape=list(samples.shape), pcm_float32_sha256=hashlib.sha256(samples.tobytes()).hexdigest(),
                             file_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    return result


from spatex_waveform_resume import VerifiedPilot, resume
restore = nullcontext()
if origin_file:
    pilot_file = os.getenv('SPATEX_CHECK_RESUME_PILOT')
    receipt = Path(pilot_file) if pilot_file else destination.parent/'raw-resumption.json'
    restore = resume(upstream,Path(origin_file),receipt,bool(pilot_file))
try:
    with patch.object(upstream, '_source_estimate_row', preserve), restore:
        upstream.main()
except VerifiedPilot:
    assert pilot_file and Path(pilot_file).is_file()
    sys.exit(0)
assert receipts
report = dict(python=sys.executable, torch=torch.__version__, outputs=receipts)
if fraction:
    report['cuda'] = dict(allocator_fraction=float(fraction),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())
pending = destination/'recordings.pending'
pending.write_text(json.dumps(report, indent=2)+'\n')
pending.replace(destination/'recordings.json')
