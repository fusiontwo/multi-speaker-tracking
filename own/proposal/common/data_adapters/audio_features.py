"""Waveform-only inference operations, with local frozen model weights."""
import json,os,sys
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.fft import rfft
ROOT=Path(__file__).resolve().parents[2]
def load(paths,a,b):
    import decimal
    start=int((decimal.Decimal(str(a))*16000).to_integral_value(rounding=decimal.ROUND_CEILING))
    end=int((decimal.Decimal(str(b))*16000).to_integral_value(rounding=decimal.ROUND_FLOOR))
    channels=[]
    for p in paths:
        with sf.SoundFile(p) as f:
            assert f.samplerate==16000 and f.channels==1 and 0<=start<end<=len(f),(p,start,end)
            f.seek(start);channels.append(f.read(end-start,dtype='float32'))
    return np.column_stack(channels)
def unit(x):
    x=np.asarray(x);return x/max(np.linalg.norm(x),1e-12)
def circular(angles):
    return np.rad2deg(np.angle(np.mean(np.exp(1j*np.deg2rad(angles)))))%360
def distance(a,b):return abs((a-b+180)%360-180)
class Voice:
    def __init__(self):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        self.torch=torch;torch.set_num_threads(1);torch.manual_seed(20261203)
        base=ROOT/'acoustic-only/checkpoint'
        tmp=ROOT/'runs'/os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')/'checkpoints/ecapa'
        self.net=EncoderClassifier.from_hparams(source=str(base),savedir=str(tmp),overrides={'pretrained_path':str(base)},run_opts={'device':'cpu'})
    def __call__(self,x):
        with self.torch.inference_mode():
            wav=self.torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))
            return unit(self.net.encode_batch(wav[None,:],normalize=False).flatten().cpu().numpy())
class Array:
    def __init__(self,xy,grid=None):
        self.xy=np.asarray(xy);self.grid=np.arange(360) if grid is None else np.asarray(grid)
        self.i,self.j=np.triu_indices(len(xy),1)
        th=np.deg2rad(self.grid);dirs=np.stack([np.cos(th),np.sin(th)],axis=1)
        freqs=np.fft.rfftfreq(512,1/16000);self.band=(freqs>=300)&(freqs<=3500);self.freq=freqs[self.band]
        delay=dirs@(self.xy[self.i]-self.xy[self.j]).T/343
        self.steer=np.exp(-2j*np.pi*delay[:,:,None]*self.freq).astype('complex64')
        self.window=np.hanning(512).astype('float32')
    def phat(self,x):
        if len(x)<512:x=np.pad(x,((0,512-len(x)),(0,0)))
        frames=np.lib.stride_tricks.sliding_window_view(x,512,axis=0)[::256]
        spec=rfft(frames*self.window,axis=-1)[:,:,self.band]
        cross=spec[:,self.i,:]*spec[:,self.j,:].conj()
        if not np.any(abs(cross)>0):raise ValueError('no cross-spectral energy')
        return (cross/np.maximum(abs(cross),1e-12)).mean(axis=0)
    def spectrum(self,phat):
        return (self.steer.reshape(len(self.grid),-1)@phat.ravel()).real
    def __call__(self,x):
        return int(self.grid[self.spectrum(self.phat(x)).argmax()])
def notsofar():
    t=np.deg2rad(np.arange(0,360,60))
    return Array(np.vstack(([0.,0.],.0425*np.stack([np.cos(t),np.sin(t)],axis=1))))
