"""Prospective paired angle sweep for the frozen PATSE, four seconds at native rate."""
from hashlib import sha256
import json
from pathlib import Path

import gpuRIR
import numpy as np
import pandas as pd
from scipy.signal import oaconvolve
import soundfile as sf
import torch

from baselines.patse.supervised_inference import load_supervised
from evaluation.io import digest
from evaluation.metrics import si_sdr
from experiments.four_patse_transfer import extraction
from experiments.reanalysis.census import OUT,read
from scripts.serial_experiments import save


def main():
    seed=231116
    rng=np.random.default_rng(seed)
    base=Path('results/metrics/four_model_validation/patse')
    weight=read(base/'selected.json')
    assert digest(weight['weight'])==weight['sha256']
    candidates=sorted(Path('data_external/four_model_patse_sources').glob('*.flac'),
                      key=lambda p:sha256((str(seed)+p.name).encode()).digest())
    chosen={}
    for p in candidates:
        if sf.info(p).duration>=4:
            chosen.setdefault(p.name.split('-')[0],p)
        if len(chosen)==12:
            break
    assert len(chosen)==12
    files=list(chosen.values())
    scenes=[]
    for i in range(6):
        room=rng.uniform([5,4,2.6],[8,6,3.5])
        centre=np.array([room[0]/2,room[1]/2,1.3])
        phi=rng.uniform(-np.pi,np.pi)
        rt=rng.uniform(.2,.5)
        scenes.append(dict(room=room.tolist(),centre=centre.tolist(),bearing_rad=phi,rt60=rt,
                           files=[str(p) for p in files[2*i:2*i+2]],noise_seed=seed+i))
    plan=dict(seed=seed,rate=16000,samples=64000,angles=[15,45,90,120],SIR_dB=0,SNR_dB=15,
              sources={str(p):digest(p) for p in files},scenes=scenes,weight=weight['sha256'],
              primary='Reference-mic SI-SDR improvement of source zero. Rotate interferer only. Paired 120 minus 15 degrees over six rooms. No tuning.')
    cfg=OUT/'bearing_plan.json'
    if cfg.exists():
        assert read(cfg)==plan
    else:
        save(cfg,plan)
    torch.set_num_threads(2)
    model,_=load_supervised(Path(weight['weight']),'cuda')
    rows=[]
    for i,s in enumerate(scenes):
        centre=np.array(s['centre'])
        mics=centre+np.array([[.025,0,0],[0,.025,0],[-.025,0,0],[0,-.025,0]])
        dry=[sf.read(p,frames=64000,dtype='float32')[0] for p in s['files']]
        noise=np.random.default_rng(s['noise_seed']).normal(size=(4,64000))
        for angle in plan['angles']:
            phi=s['bearing_rad']+np.radians([0,angle])
            xyz=centre+1.2*np.column_stack([np.cos(phi),np.sin(phi),np.zeros(2)])
            tmax=gpuRIR.att2t_SabineEstimator(40,s['rt60'])
            room=s['room']
            rir=gpuRIR.simulateRIR(room,gpuRIR.beta_SabineEstimation(room,s['rt60']),xyz,mics,
                                   gpuRIR.t2n(tmax,room),tmax,16000)
            images=np.stack([oaconvolve(v[None,:],h,axes=1)[:,:64000] for v,h in zip(dry,rir)])
            images/=np.sqrt(np.mean(images[:,0,:]**2,axis=-1))[:,None,None]
            mix=images.sum(0)
            mix+=noise*np.std(mix[0])/np.std(noise[0])*10**(-15/20)
            gain=.8/np.abs(mix).max()
            y=extraction(model,(gain*mix).astype('float32'),mics,xyz)
            for j in range(2):
                cross=[si_sdr(v*gain,y[j]) for v in images[:,0,:]]
                raw=si_sdr(images[j,0,:]*gain,mix[0]*gain)
                rows.append(dict(room=i,source=j,angle=angle,rt60=s['rt60'],raw=raw,SI_SDR=cross[j],
                                 gain=cross[j]-raw,requested_id_wins=int(np.argmax(cross))==j,rir_sha256=sha256(rir.tobytes()).hexdigest()))
    pd.DataFrame(rows).to_csv(OUT/'bearing_sweep.csv',index=False)


if __name__=='__main__':
    main()
