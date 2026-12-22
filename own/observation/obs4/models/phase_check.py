"""Regression and throughput test for phase.py against phase_export.py."""
from time import perf_counter
import numpy as np
import torch
from models.phase import PhaseCoder,geometry,patches
model = PhaseCoder()
with np.load("results/raw/phase_ref.npz") as d:
    z, mpe, wav, xyz = [torch.as_tensor(d[k]) for k in ("z","mpe","wav","xyz")]
    print('max abs diff z and mpe',[(a-b).abs().max().item() for a,b in [(z,patches(wav)),(mpe,geometry(xyz))]])
    for corrected, key in enumerate(('repeat','tile')):
        for test in (model.encode(z,mpe,corrected),model(wav,xyz,corrected)):
            errs = {k:float(np.max(np.abs(test[k].numpy()-d[key+"_"+k]))) for k in ('az','dist','el','emb')}
            print(key,errs)
            assert max(errs.values()) < 0.001
torch.manual_seed(3)
for m in (4,16):
    for b in (1,8):
        x = torch.randn(b,4000,m)
        xyz = torch.randn(m,3)*.03
        model(x,xyz)
        start = perf_counter()
        for _ in range(5):
            model(x,xyz)
        print(m,b,(perf_counter()-start)*1000/(5*b),'ms per window')
