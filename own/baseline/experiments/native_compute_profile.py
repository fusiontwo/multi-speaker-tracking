"""Count supported arithmetic on actual model forwards; inventory every uncounted operator."""
import argparse
from collections import Counter
import importlib
import json
from pathlib import Path
import resource
import time

import numpy as np
import soundfile as sf
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode,flop_registry
from evaluation.io import digest,read_jsonl

M=Path('results/metrics')
OUT=M/'native_compute'


class Operators(TorchDispatchMode):
    def __init__(self):
        super().__init__();self.calls=Counter()
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        self.calls[str(func._overloadpacket)]+=1
        return func(*args,**(kwargs or {}))


def setup(name,device):
    if name=='patse':
        from experiments.locata_patse import COHORT,CK,table,phases_from_geometry,load_supervised
        from scipy.signal import resample_poly
        s=read_jsonl(COHORT)[0];p=Path(s['recordings'][0]['audio_paths'][0])
        audio,sr=sf.read(p,dtype='float32',always_2d=True)
        x=torch.from_numpy(resample_poly(audio[:sr*4,:4],1,3,axis=0).T.copy())[None].to(device)
        net,_=load_supervised(CK/'best.pt',device)
        mic=table(p.parent/'position_array_benchmark2.txt')[[f'mic{i+1}_{j}' for i in range(4) for j in 'xyz']].to_numpy()[0].reshape(4,3)
        source=sorted(p.parent.glob('position_source_*.txt'))[0]
        direction=table(source)[['x','y','z']].to_numpy()[0]-mic.mean(0)
        xyz=torch.tensor(mic,dtype=torch.float32,device=device)[None]
        direction=torch.tensor(direction/np.linalg.norm(direction),dtype=torch.float32,device=device)[None]
        freq=torch.arange(net.win//2+1,device=device)*16000/net.win
        return lambda:net(x,phases_from_geometry(xyz,direction,freq,343.)),4.,dict(audio=digest(p),source=digest(source),checkpoint=digest(CK/'best.pt'),scope='One target, complete four-second PATSE forward including geometric phase; original four microphones. Excludes window scheduling/VAD/ASR.')
    if name=='beyond_der':
        from baselines.beyond_der.data import features
        from baselines.beyond_der.run import load_checkpoint
        from baselines.beyond_der.model import decode_segments
        src=M/'beyond_der_simulation_audit/k5_r000000/k5_r000000.wav'
        ck=Path('checkpoints/beyond_der_local_baseline/averaged.pt')
        x,sr=sf.read(src,frames=480000,always_2d=True,dtype='float32')
        model,_,_=load_checkpoint(ck,device)
        torch.backends.mha.set_fastpath_enabled(False)
        def run():
            r=model(features(x,sr)[None].to(device));decode_segments(r,len(x)/sr);return r['existence_logits']
        return run,len(x)/sr,dict(audio=digest(src),checkpoint=digest(ck),scope='30 s of actual rendered speech, mono frontend, local TA decoupled and first-stop decoding. Shapes differ from full-recording inference.')
    from experiments.mca_original_simulation import ROOT,INPUT
    row=next(r for r in json.loads(INPUT.read_text())['records'] if r['split']=='val')
    info=json.loads(Path(row['metadata']).read_text())['columns']
    with np.load(row['arrays']) as data:
        x=torch.from_numpy((data['mixture'].astype(np.float32)/float(info['mixture_scale']['values'])).T.copy()).to(device)[None]
        ann=torch.from_numpy(data['gt_spk_activity_scores'].copy()).to(device)
    if name=='mca_separator':
        from baselines.mca_dcf_ds.upstream import MCSeparator
        net=MCSeparator(channels=7,speakers=3).to(device).eval()
        ck=ROOT/'separator.pt'
        net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['model'])
        f=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature')
        stft=f.STFT(1024,256,window='hann',normalize=True).to(device)
        def run():
            z=torch.complex(*stft(x,cplx=True)).permute(0,1,3,2)
            act=(ann[torch.arange(z.shape[2],device=device)*256+512].T[None]>0).float()
            return net(z,act)['speech_masks']
        detail='Native seven-channel STFT, IPD and MC Conformer with three oracle activities; NSD, MVDR, KD and ASR excluded.'
    else:
        from baselines.spatialnet.system import SpatialSystem,paper_config
        ck=M/'spatialnet_full_source_local/latest.pt'
        net=SpatialSystem(paper_config('small')).to(device).eval()
        net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['state_dict'])
        def run():return net(x)
        detail='All seven channels, full official Small architecture with waveform analysis/synthesis. Weights are from the local in-progress training checkpoint.'
    return run,3.,dict(audio=row['arrays_sha256'],checkpoint=digest(ck),scope=detail)


def main():
    p=argparse.ArgumentParser();p.add_argument('component',choices=['beyond_der','patse','spatialnet_small','mca_separator'])
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
    torch.set_num_threads(2);torch.manual_seed(2026)
    fn,seconds,inputs=setup(a.component,a.device);audit=Operators()
    with torch.inference_mode():
        with audit,FlopCounterMode(display=False) as c:fn()
        times=[]
        if a.device=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        for i in range(3):
            start=time.perf_counter();fn()
            if a.device=='cuda':torch.cuda.synchronize()
            times.append(time.perf_counter()-start)
    per={str(k):int(v) for k,v in c.get_flop_counts()['Global'].items()}
    if c.get_total_flops()!=sum(per.values()) or not per:raise ValueError('Operation counter coverage mismatch')
    registered={str(op) for op in flop_registry}
    out=dict(component=a.component,device=a.device,input_audio_s=seconds,covered_FLOPs=c.get_total_flops(),per_op_FLOPs=per,
        observed_dispatch_calls=dict(audit.calls),observed_ops_outside_registry={k:v for k,v in audit.calls.items() if k not in registered},
        runtime_s=times,median_RTF=float(np.median(times)/seconds),
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if a.device=='cuda' else None,
        process_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,source_sha256=digest(__file__),
        torch_version=torch.__version__,inputs=inputs,
        convention='FMA is two operations under PyTorch registered shape formulas. Registered FLOPs exclude unhandled operations, such as FFTs, norms and nonlinearities. Hardware counters require privileged GPU profiling on this host. CPU and GPU records are independent processes; elapsed times include concurrent system load. No task-wide sum or fair cross-task speed ranking.')
    OUT.mkdir(exist_ok=True)
    (OUT/(a.component+'_'+a.device+'.json')).write_text(json.dumps(out,indent=2)+'\n')
    print(a.component,a.device,out['covered_FLOPs'],times,flush=True)


if __name__=='__main__':main()
