"""Frozen PhaseCoder PCM→feature shards. Reads no labels."""
import argparse
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from models.phase import PhaseCoder


def encode_scene(model,x,xyz,batch=8):
    b,n,m=x.shape
    mic=[0,2,4,6]
    assert n%3840==0 and m==8
    t=n//3840
    xp=np.pad(x[:,:,mic],[(0,0),(160,0),(0,0)])
    windows=np.lib.stride_tricks.sliding_window_view(xp,4000,axis=1)[:,::3840].swapaxes(-1,-2)
    pcm=windows.copy().reshape(b*t,4000,len(mic))
    loc=np.repeat(xyz[:,mic],t,axis=0)
    outputs={k:[] for k in ("cls","mean","emb","az")}
    for i in range(0,len(pcm),batch):
        d=model(pcm[i:i+batch],loc[i:i+batch])
        for k in outputs:
            outputs[k].append(d[k].numpy().astype(np.float16))
    return {k:np.concatenate(v).reshape(b,t,*v[0].shape[1:]) for k,v in outputs.items()}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--wait',type=int,default=160)
    p.add_argument('--splits',nargs='+',default=['dev','train','test'])
    args=p.parse_args()
    model=PhaseCoder()
    root=Path('results/raw')
    start=perf_counter()
    for split in args.splits:
        for i in range(dict(dev=8,train=32,test=24)[split]):
            src=root/f"audio_{split}_{i:04}.npz"
            dst=root/f"pc_{split}_{i:04}.npz"
            if dst.exists():
                continue
            begin=perf_counter()
            while not src.exists() and perf_counter()-begin<args.wait:
                sleep(1)
            with np.load(src) as d:
                features=encode_scene(model,d["x"],d["xyz"])
            assert all(np.isfinite(v).all() for v in features.values())
            tmp=dst.with_suffix(".partial.npz")
            np.savez(tmp,**features)
            tmp.replace(dst)
            print(dst,'sec',round(perf_counter()-begin,2),'elapsed',round(perf_counter()-start,2),flush=True)

if __name__=='__main__':
    main()
