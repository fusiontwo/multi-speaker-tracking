"""Numerical sensitivity test at fixed A1 window ends across sign-of-zero choices."""
from pathlib import Path
import json
import numpy as np
import torch
from models.phase_a1 import capture, UMA, block
from models.phase import PhaseCoder, geometry, patches
from inference.arrays import records,stream,array,groups

def run():
    raw=Path("results/raw")
    ref=np.load(raw/"phase_paircheck.npz")
    cpu=ref['p']
    ends=ref['ends']
    cached=np.load(raw/"array_N01.npz")["az"][ends//3840-1].astype(float)
    k=128
    wavs=capture()
    xyz=array(16)
    g=groups(16,4)[0]
    assert np.allclose(UMA[g],xyz[g])
    x=np.concatenate([x for j,x in zip(range(6),stream(records('n01')[0]))]).reshape(-1,16)
    one=np.stack([block(wavs,e)[:,g] for e in ends[:k]])
    two=np.stack([x[e-4000:e,g] for e in ends[:k]])
    print("pcm",np.abs(one-two).max(),"xy",np.abs(UMA[g]-xyz[g]).max())
    a=geometry(torch.as_tensor(UMA[g]))
    b=geometry(torch.as_tensor(xyz[g]))
    print("geometry",torch.abs(a-b).max())
    model=PhaseCoder()
    z=patches(torch.from_numpy(two))
    print("DC and nyquist angle",np.unique(z[:,:,:,[129,257]],return_counts=True))
    report={}
    def check(key,z):
        pred=np.concatenate([model.encode(chunk,b)['az'].numpy() for chunk in z.split(8)])
        def compare(ref):
            return dict(max_error=float(np.abs(ref[:k]-pred).max()),mean_error=float(np.abs(ref[:k]-pred).mean()),
                        disagree=int((ref[:k].argmax(-1)!=pred.argmax(-1)).sum()))
        row={"CPU":compare(cpu),"GPU":compare(cached)}
        report[key]=row
        print(key,row)
    check("base",z)
    for indices in ([129],[257],[129,257]):
        v=z.clone()
        v[:,:,:,indices]=-v[:,:,:,indices]
        check("neg"+str(indices),v)
    Path("results/raw/phase_mismatch.json").write_text(json.dumps(report,indent=2)+"\n")
if __name__=='__main__':
    run()
