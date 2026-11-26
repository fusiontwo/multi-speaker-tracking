"""Record the actual sampler prefix for the paired paper/README trial, through its first guided score."""
import argparse
from contextlib import ExitStack
import hashlib
import importlib.metadata
import json
import os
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
parser.add_argument('--trial',type=Path,help='Full original trial receipt to reproduce through its first guided score.')
parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
parser.add_argument('--cuda-memory-fraction',type=float)
parser.add_argument('--guidance-detail',action='store_true',help='Record the two loss gradients inside the first guided score.')
controls=parser.add_mutually_exclusive_group()
controls.add_argument('--deterministic-control',action='store_true',help='Run a diagnostic under PyTorch deterministic algorithms.')
controls.add_argument('--cublas-control',action='store_true',help='Set only the cuBLAS workspace condition of the deterministic run.')
args=parser.parse_args()
role='readme' if args.release_readme else 'paper'
trial=args.trial or (ROOT/'outputs/arraydps-author-demo-0001-readme-independent' if args.release_readme else
                     ROOT/'outputs/arraydps-table2-independent/0001/trial0')
prior=json.loads((trial/'recordings.json').read_bytes())
assert prior['release_readme']==args.release_readme and prior['channels']==[1,2,3,4]
assert prior['steps']==400 and prior['executable']==sys.executable
if args.trial is None:
    assert prior['seed']==1200400005
wave=Path(prior['mixture'])
assert hashlib.sha256(wave.read_bytes()).hexdigest()==prior['mixture_sha256']
audio,rate=sf.read(wave,dtype='float32',always_2d=True)
assert rate==8000 and audio.shape==(prior['frames'],4)
assert hashlib.sha256(audio.tobytes()).hexdigest()==prior['analysis_pcm_sha256']
device=torch.device(args.device)
if args.deterministic_control:
    assert args.guidance_detail
    torch.use_deterministic_algorithms(True)
if args.cublas_control:
    assert args.guidance_detail and args.device=='cuda' and not torch.are_deterministic_algorithms_enabled()
    assert os.environ.get('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
if args.cuda_memory_fraction is not None:
    assert device.type=='cuda' and 0<args.cuda_memory_fraction<=1
    torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)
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
    result=save('first_denoised',denoise(x,model,sigma))
    if args.guidance_detail:
        result.register_hook(lambda gradient: save('denoised_cotangent_'+str(len(gradient_calls)),gradient))
    return result

gradient_calls=[]
autograd_grad=torch.autograd.grad
def record_gradient(loss,x,*grad_args,**grad_kwargs):
    index=len(gradient_calls)
    save('loss_'+str(index),loss)
    result=autograd_grad(loss,x,*grad_args,**grad_kwargs)
    save('input_gradient_'+str(index),result[0])
    gradient_calls.append(index)
    return result

def spatial_output(module,inputs,result):
    if len(inputs)==3:
        save('all_channels_hat',result[1])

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
    if args.guidance_detail:
        assert args.trial and not args.release_readme
        stack.enter_context(sampler.spatialization.register_forward_hook(spatial_output))
        stack.enter_context(patch.object(torch.autograd,'grad',record_gradient))
    if args.trial:
        def separator_input(module,inputs):
            save('iva_stft',inputs[0])
        def separator_output(module,inputs,result):
            save('iva_separated_stft',result)
        stack.enter_context(sampler.IVA.separator.register_forward_pre_hook(separator_input))
        stack.enter_context(sampler.IVA.separator.register_forward_hook(separator_output))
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
if args.guidance_detail:
    assert gradient_calls==[0,1]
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
if args.trial:
    import torchiva
    receipt=dict(original=str(trial),original_receipt_sha256=hashlib.sha256((trial/'recordings.json').read_bytes()).hexdigest(),
                 python=sys.executable,device=str(device),seed=prior['seed'],cpu_threads=torch.get_num_threads(),
                 torch=str(torch.__version__),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                 cudnn_benchmark=torch.backends.cudnn.benchmark,matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                 cudnn_tf32=torch.backends.cudnn.allow_tf32,torchiva=importlib.metadata.version('torchiva'),
                 torchiva_files={f:hashlib.sha256((Path(torchiva.__file__).parent/f).read_bytes()).hexdigest()
                                 for f in ('t_iss.py','linalg.py','models/__init__.py')},
                 tensor_archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    receipt.update(guidance_detail=args.guidance_detail,deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    if args.cublas_control:
        receipt['cublas_workspace_config']=os.environ['CUBLAS_WORKSPACE_CONFIG']
    (args.output/'prefix-runtime.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(role,[(k,v.shape) for k,v in captured.items()],flush=True)
