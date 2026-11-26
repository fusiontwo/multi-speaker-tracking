"""Record the actual sampler prefix for the paired paper/README trial, through its first guided score."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from arraydps_spatial import ROOT, SRC, build_sampler, run

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('output',type=Path)
parser.add_argument('--release-readme',action='store_true')
args=parser.parse_args()
role='readme' if args.release_readme else 'paper'
trial=(ROOT/'outputs/arraydps-author-demo-0001-readme-independent' if args.release_readme else
       ROOT/'outputs/arraydps-table2-independent/0001/trial0')
prior=json.loads((trial/'recordings.json').read_bytes())
assert prior['release_readme']==args.release_readme and prior['channels']==[1,2,3,4]
assert prior['seed']==1200400005 and prior['steps']==400 and prior['executable']==sys.executable
wave=Path(prior['mixture'])
assert hashlib.sha256(wave.read_bytes()).hexdigest()==prior['mixture_sha256']
audio,rate=sf.read(wave,dtype='float32',always_2d=True)
assert rate==8000 and audio.shape==(prior['frames'],4)
assert hashlib.sha256(audio.tobytes()).hexdigest()==prior['analysis_pcm_sha256']
device=torch.device('cpu')
sampler=build_sampler(2,4,400,device)
captured={}
noise=[]

def save(key,tensor):
    assert key not in captured
    captured[key]=tensor.detach().cpu().contiguous().numpy().copy()
    return tensor

def record_schedule(steps):
    return save('schedule',schedule(steps))

def record_gamma(t):
    return save('gamma',gamma(t))

def record_iva(y,sigma):
    save('padded_mixture',y)
    x,iva=initialize(y,sigma)
    return save('initial_state',x),save('iva',iva)

def random_tensor(*args,**kwargs):
    sample=randn(*args,**kwargs)
    noise.append(sample.detach().cpu().contiguous().numpy().copy())
    return sample

def record_denoise(x,model,sigma):
    return save('first_denoised',denoise(x,model,sigma))

class FirstScoreComplete(Exception):
    pass

def first_score(x,y,sigma,i,G_conj=None):
    assert i==0 and G_conj is not None
    save('first_noisy_input',x)
    save('first_sigma',sigma)
    save('initial_filter',G_conj)
    save('first_guided_score',score(x,y,sigma,i,G_conj))
    raise FirstScoreComplete

schedule=sampler.diff_params.create_schedule
gamma=sampler.diff_params.get_gamma
score=sampler.get_score
denoise=sampler.diff_params.denoiser
initialize=sampler.iva_initialize
randn=torch.randn
with ExitStack() as stack:
    for obj,name,observer in [(sampler.diff_params,'create_schedule',record_schedule),
                              (sampler.diff_params,'get_gamma',record_gamma),
                              (sampler.diff_params,'denoiser',record_denoise),
                              (sampler,'iva_initialize',record_iva),(sampler,'get_score',first_score),
                              (torch,'randn',random_tensor)]:
        stack.enter_context(patch.object(obj,name,observer))
    try:
        run(sampler,audio,2,device,prior['seed'])
    except FirstScoreComplete:
        pass
    else:
        raise AssertionError('The native sampler did not reach the first guided score.')
for i,draw in enumerate(noise):
    captured['random_'+str(i)]=draw
assert len(noise)>=2
args.output.mkdir(parents=True,exist_ok=True)
path=args.output/(role+'.npz')
if path.exists():
    with np.load(path,allow_pickle=False) as old:
        assert old.files==list(captured) and all(np.array_equal(old[k],v) for k,v in captured.items())
else:
    pending=path.with_suffix('.pending')
    with pending.open('wb') as f:
        np.savez_compressed(f,**captured)
    pending.replace(path)
print(role,[(k,v.shape) for k,v in captured.items()],flush=True)
