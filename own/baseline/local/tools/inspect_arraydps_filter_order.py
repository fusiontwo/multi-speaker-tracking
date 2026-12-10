"""Evaluate both filter orders printed in the paper on the same first posterior update."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
sys.path.insert(0,str(base/'recipes'))
from arraydps_spatial import SRC, build_sampler


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FirstUpdateRecorded(Exception):
    pass


pilot = json.loads((root/'outputs/arraydps-equations-cpu-smoke/recordings.json').read_text())
path = root/'data/arraydps/merl-26000.wav'
assert sha(path) == pilot['mixture_sha256']
audio, rate = sf.read(str(path),frames=8192,dtype='float32',always_2d=True)
audio = audio[:,np.array(pilot['channels'])-1]
assert rate == 8000 and hashlib.sha256(audio.tobytes()).hexdigest() == pilot['analysis_pcm_sha256']
observation = torch.from_numpy(audio.T.copy())[None]
sampler = build_sampler(2,4,400,torch.device('cpu'))
schedule = sampler.diff_params.create_schedule(sampler.nb_steps)
original = sampler.get_score
out = root/'outputs/arraydps-first-filter-order'
out.mkdir(exist_ok=True)


def compare_first(x, y, t_hat, step, iva_filter=None):
    assert step == 0 and iva_filter is not None and torch.equal(y,observation)
    with torch.enable_grad():
        fixed = original(x.detach().clone(),y,t_hat,step,iva_filter).detach()
        fitted = original(x.detach().clone(),y,t_hat,step,None).detach()
    posterior_difference = fitted-fixed
    interval = schedule[1]-t_hat
    euler_difference = -interval*t_hat*posterior_difference
    assert torch.isfinite(euler_difference).all()
    arrays = dict(noisy_sources=x.detach().numpy(),iva_filter=iva_filter.detach().resolve_conj().numpy(),
                  iva_first_score=fixed.numpy(),fcp_first_score=fitted.numpy(),
                  euler_difference=euler_difference.numpy())
    destination = out/'first-update.npz'
    np.savez_compressed(destination,**arrays)
    report = dict(source_commit=pilot['source_commit'],checkpoint_sha256=json.loads((base/'locks/direct.json').read_text())['arraydps/model_ckpt.pt']['sha256'],
                  paper='2505.05657v3, Algorithm 2 lines 9–12 and Appendix C.2',
                  waveform=path.name,waveform_sha256=sha(path),analysis_pcm_sha256=pilot['analysis_pcm_sha256'],
                  channels=pilot['channels'],frames=audio.shape[0],seed=pilot['seed'],steps_in_schedule=400,step=step,
                  torch_version=torch.__version__,device='cpu',sampler_sha256=sha(SRC/'src/sampler_spatial_v1_reverb_iva_8kHz.py'),
                  fcp_sha256=sha(SRC/'src/FCP.py'),iva_sha256=sha(SRC/'src/IVA.py'),
                  t_hat=float(t_hat),next_sigma=float(schedule[1]),score_elements=fixed.numel(),
                  unequal_scores=int((fixed!=fitted).sum()),
                  relative_l2_score_difference=float(posterior_difference.norm()/fixed.norm()),
                  first_euler_delta_rms=float(euler_difference.square().mean().sqrt()),
                  first_euler_delta_max_abs=float(euler_difference.abs().max()),
                  output=str(destination.relative_to(root)),output_sha256=sha(destination),
                  tensor_sha256={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in arrays.items()})
    (base/'evidence/inputs/arraydps-first-filter-order.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)
    raise FirstUpdateRecorded


sampler.get_score = compare_first
torch.manual_seed(pilot['seed'])
try:
    sampler.separate(observation,2,torch.device('cpu'))
except FirstUpdateRecorded:
    pass
else:
    raise RuntimeError('The release sampler did not enter the first posterior update')
