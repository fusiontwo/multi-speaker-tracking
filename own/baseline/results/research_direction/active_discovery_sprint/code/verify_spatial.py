"""On-demand measurement on the three microphones that were excluded from proposal generation."""
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from pathlib import Path

import kaldiio
import numpy as np
import soundfile as sf
from common import BASE, CONFIG, MODEL, SCRATCH, unit
from features import BIN, kaldi
from signals import FS,N,STEER,CIRC,stft,evidence,direction_vector,reconstruct


class Verifier:
    def __init__(self,work):
        self.work=Path(work);self.net=self.work/'verify.raw'
        subprocess.run([BIN/'nnet3-copy','--nnet-config='+str(MODEL/'extract.config'),MODEL/'final.raw',self.net],
                       check=True,stderr=subprocess.DEVNULL)
        self.mean=kaldiio.load_mat(str(MODEL/'mean.vec'))
        self.transform=kaldiio.load_mat(str(MODEL/'transform.mat'))

    def observe(self,row,block,angle,acoustic):
        started=perf_counter()
        mics=CONFIG['verification_mics'];x=[]
        for j in mics:
            wav,sr=sf.read(row['files'][j],start=FS*block,frames=FS,dtype='int16')
            assert sr==FS and len(wav)==FS
            x.append(wav)
        z=stft(np.stack(x,axis=1))
        h=evidence(z,mics)
        distance=np.roll(CIRC,angle)
        k=int(np.argmax(np.where(distance<=2,h,-1)))
        energy=float(h[distance<=2].sum())
        best=max(np.roll(h,j)[:5].sum() for j in range(N))
        strength=energy/max(float(best),1e-6)
        s=direction_vector(h,k)
        t_sp=perf_counter()-started
        if not acoustic:return dict(strength=strength,sp=s,ac=None,seconds=t_sp,spatial_seconds=t_sp)
        # Request an acoustic observation of the same direction from the disjoint microphone subset.
        aligned=STEER[:,mics,k].conj()[:,:,None]*z
        coh=np.abs(np.mean(aligned/np.maximum(abs(aligned),1e-4),axis=1))**2
        y=reconstruct(aligned.mean(1)*np.clip((coh-.2)/.8,.05,1.))
        with TemporaryDirectory(dir=self.work) as folder:
            p=Path(folder)
            with kaldiio.WriteHelper('ark:'+str(p/'wave')) as f:f('q',(FS,y))
            q=kaldi(p,self.net)['q']
        a=unit(self.transform@(q-self.mean))
        return dict(strength=strength,sp=s,ac=a,seconds=perf_counter()-started,spatial_seconds=t_sp)
