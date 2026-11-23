"""Replay two candidate processing actions; all cached outputs are counterfactuals."""
from time import perf_counter
import numpy as np
import torch
from baselines.spatialnet.infer_milestone import extract
from baselines.spatialnet.system import load_trained
from .common import *

def main():
    torch.set_num_threads(2);torch.manual_seed(2026)
    ck=Path('results/metrics/spatialnet_full_source_recovery/epoch_001.pt')
    model=load_trained(ck,'cuda')[0].eval()
    for s in read(ROOT/'protocol.json')['roster']:
        data=waves(s);costs=[]
        for i in range(COUNT):
            dest=SCRATCH/key(s,i);dest.mkdir(parents=True,exist_ok=True)
            x=data[i*BLOCK*SR:(i+1)*BLOCK*SR]
            start=perf_counter()
            rms=np.mean(x.reshape(-1,320,7)**2,axis=1)+1.e-10
            contrast=np.quantile(rms,.85,axis=0)/np.quantile(rms,.2,axis=0)
            ch=1+int(np.argmax(contrast[1:]))
            subset=x[:,ch].copy(); tc=perf_counter()-start
            sf.write(dest/'channel.wav',subset,SR,subtype='FLOAT')
            start=perf_counter()
            with torch.inference_mode():out,_=extract(model,x,SR,'cuda')
            energy=np.sum(out.astype(np.float64)**2,axis=1)
            chosen=int(np.argmax(energy))
            torch.cuda.synchronize();ts=perf_counter()-start
            sf.write(dest/'spatialnet.wav',out[chosen],SR,subtype='FLOAT')
            costs.append(dict(channel=tc,spatialnet=ts,channel_index=ch,stream=chosen,energy=energy.tolist()))
        save(ROOT/'streams'/f"{s['session']}.json",dict(weight=sha(ck),rows=costs))
        print('streams',s['session'],flush=True)
if __name__=='__main__':main()
