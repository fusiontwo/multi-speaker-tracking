"""Test whether computing two posterior draws together preserves the single-draw guided score."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from arraydps_spatial import ROOT,SRC,build_sampler

base=Path(__file__).resolve().parents[1]


def digest(b):
    return hashlib.sha256(b).hexdigest()


def stats(reference,value):
    a=reference.detach().cpu().contiguous().numpy()
    b=value.detach().cpu().contiguous().numpy()
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    return dict(shape=list(a.shape),equal=int(np.count_nonzero(a==b)),total=a.size,
                max_abs=float(np.abs(a-b).max()),rms=float(np.mean(np.square(a.astype('float64')-b))**.5),
                single_sha256=digest(a.tobytes()),batch_sha256=digest(b.tobytes()))


class FirstScore(Exception):
    pass


def main(device_name):
    torch.set_num_threads(1)
    device=torch.device(device_name)
    folder=ROOT/'data/arraydps/merl-2mix-test/0000'
    row=json.loads((folder/'manifest.json').read_bytes())['files']['mix']
    wave=folder/row['file']
    assert digest(wave.read_bytes())==row['sha256']
    raw,rate=sf.read(wave,frames=8192,always_2d=True,dtype='float32')
    assert raw.shape[0]==8192 and rate==8000
    y=torch.from_numpy(raw[:,:4].T.copy()).to(device).unsqueeze(0)
    seeds=[json.loads((ROOT/'outputs/arraydps-table2-primary/0000'/f'trial{t}'/'recordings.json').read_bytes())['seed'] for t in (0,1)]
    assert len(set(seeds))==2
    expected=json.loads((base/'locks/direct.json').read_bytes())['arraydps/model_ckpt.pt']['sha256']
    assert digest((ROOT/'models/arraydps/model_ckpt.pt').read_bytes())==expected
    sampler=build_sampler(2,4,400,device)
    original_score=sampler.get_score
    original_denoise=sampler.diff_params.denoiser
    states=[]
    denoised=[]
    def denoise(*args,**kwargs):
        tensor=original_denoise(*args,**kwargs)
        denoised.append(tensor.detach().clone())
        return tensor
    def capture(x,mix,sigma,step,G_conj=None):
        assert step==0 and G_conj is not None and torch.equal(mix,y)
        t=time.perf_counter()
        answer=original_score(x,mix,sigma,step,G_conj)
        if device.type=='cuda':
            torch.cuda.synchronize()
        states.append(dict(x=x.detach().clone(),sigma=sigma.detach().clone(),G=G_conj.detach().clone(),
                           score=answer.detach().clone(),seconds=time.perf_counter()-t))
        raise FirstScore
    with patch.object(sampler,'get_score',capture),patch.object(sampler.diff_params,'denoiser',denoise):
        for seed in seeds:
            torch.manual_seed(seed)
            try:
                sampler.separate(y,2,device)
            except FirstScore:
                pass
    assert len(states)==len(denoised)==2
    a,b=states
    assert torch.equal(a['sigma'],b['sigma']) and not torch.equal(a['x'],b['x'])
    inputs=torch.cat([a['x'],b['x']])
    mix=torch.cat([y,y])
    filters=torch.cat([a['G'],b['G']])
    reference=torch.cat([a['score'],b['score']])
    reference_denoiser=torch.cat(denoised)
    sigma=a['sigma']
    comparisons={}
    norm=torch.linalg.vector_norm
    def per_draw(gradient,*args,**kwargs):
        if not args and not kwargs and gradient.shape==inputs.shape:
            return norm(gradient.view(2,-1),dim=1).repeat_interleave(2).unsqueeze(1)
        return norm(gradient,*args,**kwargs)
    for label,normalizer in [('joint_norm',norm),('per_draw_norm',per_draw)]:
        denoised.clear()
        before=time.perf_counter()
        with patch.object(sampler.diff_params,'denoiser',denoise),patch.object(torch.linalg,'vector_norm',normalizer):
            out=original_score(inputs.detach().clone(),mix,sigma,0,filters)
        if device.type=='cuda':
            torch.cuda.synchronize()
        elapsed=time.perf_counter()-before
        assert len(denoised)==1
        comparisons[label]=dict(denoised=stats(reference_denoiser,denoised[0]),score=stats(reference,out),seconds=elapsed)
    report=dict(device=device_name,torch=torch.__version__,python=sys.executable,seed=seeds,raw_sha256=row['sha256'],
                selected_pcm_sha256=digest(raw[:,:4].T.copy().tobytes()),samples=8192,channels=4,speakers=2,
                checkpoint_sha256=expected,sampler_sha256=digest((SRC/'src/sampler_spatial_v1_reverb_iva_8kHz.py').read_bytes()),
                scope='First guided score of a one-second raw prefix with two pre-existing trial seeds. No full-schedule or throughput equivalence established.',
                sequential_seconds=[s['seconds'] for s in states],comparisons=comparisons)
    (base/'evidence/inputs'/f'arraydps-trial-batch-first-score-{device_name}.json').write_text(json.dumps(report,indent=2)+'\n')
    for label,result in comparisons.items():
        print(label,result['denoised']['max_abs'],result['score']['max_abs'],result['score']['equal'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('cpu','cuda'),required=True)
    main(parser.parse_args().device)
