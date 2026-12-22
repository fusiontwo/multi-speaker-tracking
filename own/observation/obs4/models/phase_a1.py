"""Inference only. Trailing 250 ms windows ending every 320 ms of the whole A1 capture."""
from pathlib import Path
from time import perf_counter
import argparse
import numpy as np
from scipy.io import wavfile
import torch

from models.phase import PhaseCoder

ROOT = Path(__file__).resolve().parents[4]
N01 = ROOT / "uma16-data-gen/data/N01_2026-11-25"
A1 = N01 / "episodes/A1"
# /uma16-data-gen/recover16/qc.py, 1-based channel order.
UMA = .021*np.array([[1,-3,0],[3,-3,0],[1,-1,0],[3,-1,0],[1,1,0],[3,1,0],[1,3,0],[3,3,0],
                    [-3,3,0],[-1,3,0],[-3,1,0],[-1,1,0],[-3,-1,0],[-1,-1,0],[-3,-3,0],[-1,-3,0]])
def capture():
    files = sorted((A1 / 'unzipped_16channel').glob('A1-mic-*.wav'))
    assert len(files)==16
    waves = []
    for f in files:
        fs, wav = wavfile.read(f,mmap=True)
        assert fs==16000 and wav.dtype==np.int32 and wav.ndim==1
        waves.append(wav)
    assert len(set(map(len,waves)))==1
    return waves

def block(waves, end):
    return np.stack([w[end-4000:end] for w in waves],axis=-1).astype(np.float32)*np.float32(2**-31)

def run(corrected=False):
    waves = capture()
    ends = np.arange(5120,len(waves[0])+1,5120)
    xyz = torch.as_tensor(UMA)
    model = PhaseCoder()
    model(torch.zeros(1,4000,16),xyz,corrected)
    timings = []
    outputs = {}
    t0 = perf_counter()
    print(len(ends), "windows", "corrected" if corrected else "official",flush=True)
    for i,end in enumerate(ends):
        x = torch.from_numpy(block(waves,end)[None])
        start = perf_counter()
        z = model(x,xyz,corrected)
        timings.append(1000*(perf_counter()-start))
        for k,v in z.items():
            outputs.setdefault(k,[]).append(v.numpy())
        if (i+1)%200==0:
            print(i+1, "elapsed",round(perf_counter()-t0,2),flush=True)
    outputs = {k:np.concatenate(v) for k,v in outputs.items()}
    assert all(np.isfinite(t).all() for t in outputs.values())
    dst = "results/raw/phase_A1"+("_tile" if corrected else "")+".npz"
    np.savez(dst,**outputs,ends=ends,xyz=UMA,inference_ms=timings)
    print(dst, "p50/p95/p99",np.percentile(timings,[50,95,99]),"elapsed",perf_counter()-t0)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--corrected',action="store_true")
    run(p.parse_args().corrected)
