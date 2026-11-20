"""Oracle-geometry, free-field identifiability sanity check; no physical-array claim."""
import time
import numpy as np
import pandas as pd
import soundfile as sf
from .synthetic import sources,microphones,delay,ds,SR
from .metrics import sisdr
from .common import ROOT,dump,provenance

def main():
    src=sources();a,_=sf.read(src[0]['path'],dtype='float32');b,_=sf.read(src[1]['path'],dtype='float32')
    n=min(len(a),len(b));a=a[:n];b=b[:n];a/=np.sqrt(np.mean(a*a));b/=np.sqrt(np.mean(b*b));m=microphones();rows=[]
    for seed in [41,97]:
      rng=np.random.default_rng(seed)
      for angle in [0,5,15,30,60,90,180]:
        positions=[np.array([1.5,0,.15]),np.array([1.5*np.cos(np.deg2rad(angle)),1.5*np.sin(np.deg2rad(angle)),.15])]
        images=[]
        for wave,pos in zip([a,b],positions):
            distances=np.linalg.norm(m-pos,axis=1)
            images.append(np.stack([delay(wave,.1+d/343,n)/d for d in distances],axis=1))
        mix=sum(images)+rng.normal(0,.001,(n,16))
        for k in [1,2,4,8,12,16]:
            chs=np.linspace(0,15,k,dtype=int);t=time.perf_counter();y=ds(mix,positions[0],chs);dt=time.perf_counter()-t
            target=ds(images[0],positions[0],chs);interferer=ds(images[1],positions[0],chs)
            rows.append(dict(seed=seed,angle_deg=angle,k=k,sisdr=sisdr(images[0][:,0],y),
                sir_db=float(10*np.log10(np.sum(target**2)/np.sum(interferer**2))),seconds=dt,
                scope='simulated free-field, simultaneous two sources, known geometry'))
    pd.DataFrame(rows).to_csv(ROOT/'results/spatial_limits.csv',index=False)
    dump(ROOT/'results/spatial_limits_provenance.json',provenance({'positions':'1.5m radius, 0.15m height','seeds':[41,97]}))

if __name__=='__main__':main()
