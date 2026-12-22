"""CPU replay of all matched 4-channel endpoints to isolate platform differences."""
from time import perf_counter
from pathlib import Path
import json
import numpy as np
from models.phase import PhaseCoder
from models.phase_a1 import capture, UMA, block
from models.phase_a1_score import score

def run():
    raw=Path("results/raw")
    wavs=capture()
    ends=np.arange(15360,len(wavs[0])+1,15360)
    m=PhaseCoder()
    coords=[1,7,8,14]
    p=[]
    times=[]
    for t in ends:
        x=block(wavs,t)[:,coords]
        start=perf_counter()
        p.append(m(x[None],UMA[coords])['az'].numpy()[0])
        times.append(1000*(perf_counter()-start))
    np.savez(raw/'phase_paircheck.npz',ends=ends,p=p,inference_ms=times)
    gpu=np.load(raw/'array_N01.npz')['az'][ends//3840-1]
    idx=np.argmax(p,axis=1)
    with np.load(raw/'phase_A1_reference.npz') as d:
        i=ends//5120-1
        assert np.array_equal(ends,d['ends'][i])
        act,stable,power=d['active'][i],d['stable'][i],d['power'][i]
        rank=np.argsort(-np.where(act,power,-1),axis=1)
        s=stable&(act.sum(1)==1)
        ov=stable&(act.sum(1)==2)&((power>0).sum(1)==2)
        report=score(idx,d['nominal'],ov,rank,s,10,-180)
    report.update(n=len(ends),argmax_disagreement=int((idx!=gpu.argmax(-1)).sum()),
                  max_prob_error=float(np.abs(p-gpu).max()),p50_p95_p99=np.percentile(times,[50,95,99]).tolist())
    print(report)
    (raw/'phase_paircheck.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    run()
