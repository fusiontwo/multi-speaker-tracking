"""Check truncated, future-modified and target-free PCM against stored features."""
import json
from pathlib import Path
import numpy as np
from models.phase_shards import encode_scene
from models.phase import PhaseCoder

def main():
    model=PhaseCoder()
    with np.load("results/raw/audio_train_0000.npz") as z:
        x,xyz=z["x"][:1],z["xyz"][:1]
    cut=3840*8
    altered=x.copy()
    altered[:,cut:]=np.random.default_rng(42).normal(size=x[:,cut:].shape)
    first=encode_scene(model,x[:,:cut],xyz)
    changed=encode_scene(model,altered,xyz)
    other=np.random.default_rng(82).normal(size=x.shape).astype(x.dtype)
    together=encode_scene(model,np.concatenate([x,other]),np.concatenate([xyz,xyz]))
    errors={}
    with np.load("results/raw/pc_train_0000.npz") as cache:
        for k,a in first.items():
            errors[k]=[]
            for v in [changed,together,cache]:
                diff=float(np.abs(a-v[k][:1,:8]).max())
                assert diff==0
                errors[k].append(diff)
    print(errors)
    Path("results/raw/phase_causality.json").write_text(json.dumps(errors,indent=2)+'\n')

if __name__=='__main__':
    main()
