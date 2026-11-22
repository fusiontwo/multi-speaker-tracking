"""Unmodified upstream architecture + upstream STFT/Norm, strict checkpoint loading."""
from pathlib import Path
import argparse,json,sys,time
import numpy as np
import torch,yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'vendor/nbss'))
from models.arch.SpatialNet import SpatialNet
from models.io.stft import STFT
from models.io.norm import Norm
from evaluation.io import digest

def make_model(config=None):
    cfg=yaml.safe_load(Path(config or ROOT/'vendor/nbss/configs/SpatialNet.yaml').read_text())['model']
    args=dict(cfg['arch']['init_args']);args.setdefault('dim_input',2*len(cfg['channels']));args.setdefault('dim_output',4)
    return SpatialNet(**args),STFT(**cfg['stft']['init_args']),Norm(**cfg['norm']['init_args']),cfg

def forward(arch,stft,norm,x,channels,ref_channel):
    X,n=stft.stft(x[:,channels]);X,paras=norm.norm(X,ref_channel=channels.index(ref_channel))
    X=X.permute(0,2,3,1);B,F,T,C=X.shape
    y=arch(torch.view_as_real(X).reshape(B,F,T,2*C))
    y=torch.view_as_complex(y.float().reshape(B,F,T,-1,2)).permute(0,3,1,2)
    return stft.istft(norm.inorm(y,paras),n)

def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--checkpoint');p.add_argument('--config');p.add_argument('--input');p.add_argument('--output',default='results/logs/spatialnet_smoke.json');p.add_argument('--device',default='cuda');p.add_argument('--sample-rate',type=int,default=8000);a=p.parse_args()
    torch.manual_seed(2026);torch.set_num_threads(4);device=torch.device(a.device)
    arch,stft,norm,cfg=make_model(a.config);weight_hash=None
    if a.checkpoint:
        ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=True);state=ckpt.get('state_dict',ckpt)
        state={k.removeprefix('arch.'):v for k,v in state.items() if k.startswith('arch.')} if any(k.startswith('arch.') for k in state) else state
        arch.load_state_dict(state,strict=True);weight_hash=digest(a.checkpoint)
    elif not a.smoke:raise ValueError('Trained checkpoint required; random weights are restricted to --smoke')
    if a.input:
        import soundfile as sf
        raw,sr=sf.read(a.input,dtype='float32',always_2d=True)
        if sr!=a.sample_rate:raise ValueError('Sample rate mismatch: explicit common-channel resampling required')
        x=torch.from_numpy(raw.T)[None]
    elif a.smoke:x=torch.randn(1,max(cfg['channels'])+1,a.sample_rate)
    else:raise ValueError('--input required')
    arch.eval().to(device);stft.to(device);norm.to(device);x=x.to(device)
    if device.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    with torch.no_grad():y=forward(arch,stft,norm,x,cfg['channels'],cfg['ref_channel'])
    if device.type=='cuda':torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    if not torch.isfinite(y).all():raise ValueError('Nonfinite output')
    out=dict(status='untrained_shape_smoke_only' if weight_hash is None else 'completed',seed=2026,device=str(device),
        input_shape=list(x.shape),output_shape=list(y.shape),parameters=sum(p.numel() for p in arch.parameters()),
        elapsed_seconds=elapsed,model_RTF=elapsed/(x.shape[-1]/a.sample_rate),
        peak_gpu_memory_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None,
        checkpoint_sha256=weight_hash,upstream_commit='cc42fc8ad2e6642c09b8f4169a85b4766dc22b7e',
        note='Smoke timing is not a trained-model dataset benchmark. FLOPs not measured.')
    Path(a.output).parent.mkdir(parents=True,exist_ok=True);Path(a.output).write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
    if weight_hash:np.save(Path(a.output).with_suffix('.npy'),y.detach().cpu().numpy())
if __name__=='__main__':main()
