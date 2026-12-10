"""Compare the published guidance normalizations at exactly the same first denoiser input."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from arraydps_spatial import ROOT, SRC, build_sampler

base=Path(__file__).resolve().parents[1]
evidence=base/'evidence/inputs'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stats(x):
    x=np.asarray(x,dtype=np.float64)
    return dict(max_abs=float(np.abs(x).max()),rms=float(np.sqrt(np.mean(x*x))),norm=float(np.linalg.norm(x)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--release-guidance',action='store_true')
    p.add_argument('--compare',action='store_true')
    args=p.parse_args()
    folder=ROOT/'outputs/arraydps-0001-guidance-control'
    folder.mkdir(exist_ok=True)
    prefix=evidence/'arraydps-first-step-0001.json'
    prior=json.loads(prefix.read_bytes())
    first=ROOT/'outputs/arraydps-0001-first-step/paper.npz'
    assert sha(first)==prior['raw_tensor_archives']['paper.npz']
    if args.compare:
        with np.load(folder/'paper.npz') as paper,np.load(folder/'release.npz') as source,np.load(first) as native:
            assert np.array_equal(paper['denoised'],source['denoised']) and np.array_equal(paper['denoised'],native['first_denoised'])
            assert np.array_equal(paper['score'],native['first_guided_score'])
            g1,g2=paper['gradient_0'],paper['gradient_1']
            actual=source['gradient_0']
            expected=g1/4+np.float32(1.3)*g2
            relative=stats(actual-expected)['norm']/stats(actual)['norm']
            assert relative<1e-4
            prior_score=(paper['denoised']-native['first_noisy_input'])/native['first_sigma']**2
            directions=[(prior_score-data['score']).astype(np.float64).ravel() for data in (paper,source)]
            cosine=float(np.dot(*directions)/(np.linalg.norm(directions[0])*np.linalg.norm(directions[1])))
            report=dict(scope='One fixed Table 2 mixture, first step only. Both samplers use the same four-channel filter, hop 64, weight 1.3, step, sigma and noisy signal.',
                        checkpoint_sha256=prior['checkpoint_sha256'],prefix_sha256=sha(prefix),index=prior['index'],seed=prior['seed'],
                        compared_files_sha256=[sha(folder/(k+'.npz')) for k in ('paper','release')],
                        identical_denoised_samples=paper['denoised'].size,reference_channel_weight=1.3,
                        common_denoised_sha256=hashlib.sha256(paper['denoised'].tobytes()).hexdigest(),
                        combined_gradient_relative_error=relative,guidance_cosine=cosine,
                        guidance_norm=[float(np.linalg.norm(g)) for g in directions],
                        guided_score_difference=stats(paper['score']-source['score']))
            dest=evidence/'arraydps-0001-same-state-guidance.json'
            dest.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
            print(report,flush=True)
        return
    torch.set_num_threads(1)
    torch.manual_seed(prior['seed'])
    sampler=build_sampler(2,4,400,torch.device('cpu'))
    assert sampler.ref_loss_weight==1.3 and sampler.ref_loss_snr_threshold==float('inf')
    with np.load(first,allow_pickle=False) as inputs:
        x,y,sigma,filters=[torch.as_tensor(inputs[k].copy()) for k in ('first_noisy_input','padded_mixture','first_sigma','initial_filter')]
    denoise=sampler.diff_params.denoiser
    grad=torch.autograd.grad
    state={}
    def observed_denoise(*args,**kwargs):
        value=denoise(*args,**kwargs)
        state['denoised']=value.detach().numpy().copy()
        return value
    def observed_gradient(*args,**kwargs):
        gradients=grad(*args,**kwargs)
        assert len(gradients)==1
        key='gradient_'+str(sum(k.startswith('gradient_') for k in state))
        state[key]=gradients[0].detach().numpy().copy()
        return gradients
    with patch.object(sampler.diff_params,'denoiser',observed_denoise),patch.object(torch.autograd,'grad',observed_gradient):
        state['score']=sampler.get_score(x,y,sigma,0,filters).detach().numpy().copy()
    assert sum(k.startswith('gradient_') for k in state)==(1 if args.release_guidance else 2)
    target=folder/('release.npz' if args.release_guidance else 'paper.npz')
    if target.exists():
        with np.load(target) as old:
            assert set(old.files)==state.keys() and all(np.array_equal(old[k],v) for k,v in state.items())
    else:
        temp=target.with_suffix('.pending')
        with temp.open('wb') as f:
            np.savez_compressed(f,**state)
        temp.replace(target)
    print(SRC.name,sha(target),flush=True)


if __name__=='__main__':
    main()
