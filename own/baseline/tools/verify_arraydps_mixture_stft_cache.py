"""Check fixed-observation FCP caching against upstream on original full MERL observations and source gradients."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
import soundfile as sf
import torch

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
src=root/'src/arraydps'
patch=base/'patches/arraydps-fcp-prepared-mixture.patch'
rev=json.loads((base/'locks/sources.json').read_bytes())['arraydps']['commit']

def digest(path):
    with path.open('rb') as stream:
        checksum=hashlib.sha256()
        for block in iter(lambda:stream.read(1<<20),b''):
            checksum.update(block)
        return checksum.hexdigest()

def read_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def differences(a,b):
    a,b=a.detach(),b.detach()
    assert a.dtype==b.dtype and a.shape==b.shape
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return dict(sha256=[tensor_hash(a),tensor_hash(b)],different_values=int(torch.count_nonzero(a!=b)),
                max_abs=float((a-b).abs().max()),elements=a.numel())


def test(original,candidate,speakers,channels,index,device,trace=False):
    folder=root/f'data/arraydps/merl-{speakers}mix-test'/f'{index:04d}'
    row=json.loads((folder/'manifest.json').read_bytes())
    files=['mix',*(f's{k+1}' for k in range(speakers))]
    waves=[]
    for key in files:
        path=folder/(key+'.flac')
        assert digest(path)==row['files'][key]['sha256']
        wave,sr=sf.read(path,always_2d=True,dtype='float32')
        assert sr==8000 and len(wave)==row['files'][key]['frames']
        waves.append(wave.T)
    mix=torch.tensor(waves[0][:channels].copy(),device=device).unsqueeze(0)
    anchor=torch.tensor(np.stack([v[0] for v in waves[1:]]),device=device).unsqueeze(0)
    def execute(module,use_cache):
        called={'stft':0,'inverse_power':0}
        intermediates={}
        op=module.FCP_V1(n_fft=512,hop_length=64,win_length=512,lambda_reg=0.002,
                         n_frames_past=13,n_frames_future=0,fcp_epsilon=0.001)
        stft=op.STFT
        inverse=module.compute_inverse_power
        def count_stft(*a,**kw):
            called['stft']+=1
            output=stft(*a,**kw)
            if trace and a[0].shape[0]==channels and 'mixture_stft' not in intermediates:
                intermediates['mixture_stft']=output.detach()
            return output
        def count_inverse(*a,**kw):
            called['inverse_power']+=1
            output=inverse(*a,**kw)
            if trace and 'inverse_power' not in intermediates:
                intermediates['inverse_power']=output[0].detach()
            return output
        op.STFT=count_stft
        module.compute_inverse_power=count_inverse
        if device=='cuda':torch.cuda.synchronize()
        began=time.perf_counter()
        try:
            prepared=op.prepare_mixture(mix) if use_cache else None
            opts={'prepared':prepared} if use_cache else {}
            products=[]
            initial,_=op(anchor,mix,**opts)
            if trace:
                intermediates['initial_filter']=initial.detach()
            for fixed in (True,False):
                # Fresh autograd graph in both filter modes, including the two paper losses.
                x=anchor.clone().requires_grad_()
                filters,images=op(x,mix,initial if fixed else None,**opts)
                residual=images.sum(dim=1)-mix
                g_all,=torch.autograd.grad(residual.square().sum(),x,retain_graph=True)
                g_ref,=torch.autograd.grad(residual[:,0].square().sum(),x)
                products.extend([filters,images,g_all,g_ref])
            if device=='cuda':torch.cuda.synchronize()
            seconds=time.perf_counter()-began
            if use_cache:
                try:op(anchor,mix.clone(),prepared=prepared)
                except ValueError:pass
                else:raise AssertionError('Different observation accepted')
            return products,seconds,called,intermediates
        finally:module.compute_inverse_power=inverse
    first,t1,c1,stages1=execute(original,False)
    second,t2,c2,stages2=execute(candidate,True)
    assert c1=={'stft':6,'inverse_power':2} and c2=={'stft':4,'inverse_power':1}
    if trace:
        repeat,_,c3,stages3=execute(original,False)
        assert c1==c3 and stages1.keys()==stages2.keys()==stages3.keys()
        names=['filter','images','all_channels_gradient','reference_channel_gradient']
        names=[mode+'_'+k for mode in ('fixed','reestimated') for k in names]
        for stages,products in [(stages1,first),(stages2,second),(stages3,repeat)]:
            stages.update(zip(names,products,strict=True))
        return dict(speakers=speakers,channels=channels,frames=mix.shape[-1],
                    raw_sha256={k:row['files'][k]['sha256'] for k in files},
                    upstream_repeat={k:differences(stages1[k],stages3[k]) for k in stages1},
                    upstream_cached={k:differences(stages1[k],stages2[k]) for k in stages1},
                    upstream_calls=c1,cached_calls=c2)
    matches=[]
    for a,b in zip(first,second,strict=True):
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        assert torch.equal(a,b)
        matches.append(tensor_hash(a))
    return dict(speakers=speakers,channels=channels,index=index,frames=mix.shape[-1],
                raw_sha256={k:row['files'][k]['sha256'] for k in files},exact_product_sha256=matches,
                product_order=['filter','images','all_channels_gradient','reference_channel_gradient']*2,
                upstream_calls=c1,cached_calls=c2,upstream_seconds=t1,cached_seconds=t2)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--trace-differences',action='store_true',help='Preserve both upstream-repeat and candidate differences for diagnosis.')
    parser.add_argument('--deterministic-control',action='store_true')
    args=parser.parse_args()
    if args.device=='cuda':torch.cuda.set_per_process_memory_fraction(0.15)
    if args.deterministic_control:
        assert args.trace_differences and os.getenv('CUBLAS_WORKSPACE_CONFIG')==':4096:8'
        torch.use_deterministic_algorithms(True)
    upstream=src/'src/FCP.py'
    assert upstream.read_bytes()==subprocess.check_output(['git','-C',src,'show',rev+':src/FCP.py'])
    before=read_module('upstream_fcp',upstream)
    with TemporaryDirectory() as temp:
        work=Path(temp);(work/'src').mkdir()
        shutil.copyfile(upstream,work/'src/FCP.py')
        subprocess.run(['patch','-p1','-i',patch],cwd=work,check=True)
        after=read_module('candidate_fcp',work/'src/FCP.py')
        tests=[test(before,after,k,m,0,args.device,args.trace_differences) for k,m in [(2,4),(3,4)]]
        result=dict(device=args.device,source_commit=rev,original_sha256=digest(upstream),patch_sha256=digest(patch),
                    patched_sha256=digest(work/'src/FCP.py'),runs=tests,
                    scope='Fixed full-waveform FCP values and gradients. Timings include preparation; no sampler speedup or full-run equivalence inferred.')
    dest=base/'evidence/inputs'/f'arraydps-mixture-stft-cache-{args.device}.json'
    if args.trace_differences:
        suffix='deterministic' if args.deterministic_control else 'default'
        result['torch_version']=torch.__version__
        result['deterministic_algorithms']=torch.are_deterministic_algorithms_enabled()
        result['cublas_workspace_config']=os.getenv('CUBLAS_WORKSPACE_CONFIG')
        dest=dest.with_name(dest.stem+'-trace-'+suffix+'.json')
    dest.write_text(json.dumps(result,indent=2)+'\n')
    print([(t['speakers'],t['frames'],t['upstream_calls'],t['cached_calls']) for t in tests])
if __name__=='__main__':main()
