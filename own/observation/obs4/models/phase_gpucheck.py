"""Isolate signed FFT angle branches by swapping CPU and GPU transforms separately."""
import json
from pathlib import Path
import numpy as np
import torch

from models.phase import PhaseCoder, geometry, patches
from inference.arrays import records,stream,array,groups

def main():
    free,total=torch.cuda.mem_get_info()
    assert free>900*2**20
    torch.cuda.set_per_process_memory_fraction(380*2**20/total)
    pcm=next(stream(records('n01')[0]))
    g=groups(16,4)[0]
    x=np.r_[np.zeros((160,16),'f'),pcm.reshape(-1,16)][:,g]
    x=np.lib.stride_tricks.sliding_window_view(x,4000,axis=0)[::3840].transpose(0,2,1).copy()
    xyz=array(16)[g]
    print('PCM',x.flags,xyz)
    cache=np.load("results/raw/array_N01.npz")["az"][:len(x)].astype(float)
    loc=torch.from_numpy(xyz)
    a=geometry(loc)
    b=geometry(loc.cuda()).cpu()
    print('geometry',float((a-b).abs().max()))
    cpu=PhaseCoder()
    gpu=PhaseCoder().cuda()
    u=torch.from_numpy(x)
    z=patches(u)
    w=patches(u.cuda()).cpu()
    gap=(z-w).abs()
    print('patch max',gap.max().item(),'top delta bins',[(i,float(gap[...,i].max()),int((gap[...,i]>1).sum())) for i in range(258) if gap[...,i].max()>.1])
    print('GPU endpoint angles',np.unique(w.numpy()[...,[129,257]],return_counts=True))
    report={}
    def compare(key,q,r):
        row=dict(max_error=float(np.abs(q-r).max()),mae=float(np.abs(q-r).mean()),argmax_disagreement=int((q.argmax(-1)!=r.argmax(-1)).sum()))
        report[key]=row
        print(key,row)
    def encode(model,p,mpe):
        dev=model.cls_tokens.device
        return np.concatenate([model.encode(i.to(dev),mpe.to(dev))["az"].cpu().numpy() for i in p.split(4)])
    p=encode(cpu,z,a)
    q=encode(gpu,w,b)
    compare("cache_vs_gpu",cache,q)
    compare("cpu_vs_gpu",p,q)
    compare("cpu_fft_gpu_model_vs_cpu",encode(gpu,z,a),p)
    compare("gpu_fft_cpu_model_vs_gpu",encode(cpu,w,b),q)
    corrected=w.clone()
    corrected[...,129]=z[...,129]
    corrected[...,257]=z[...,257]
    compare("replace_dc_nyq_vs_cpu",encode(cpu,corrected,b),p)
    print("peak CUDA MB",torch.cuda.max_memory_reserved()/2**20)
    Path("results/raw/phase_gpucheck.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":
    main()
