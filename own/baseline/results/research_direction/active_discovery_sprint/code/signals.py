"""Causal one-second physical candidate front end. Angles index relative hypotheses, not measured DOA."""
import importlib.util
from pathlib import Path
import numpy as np
from scipy import signal
from scipy.special import expit
import webrtcvad
from common import BASE, CONFIG, unit

FS=16000
FFT=512
HOP=160
N=CONFIG['direction_bins']
BAND=np.arange(14,110)
ANGLE=np.arange(N)*2*np.pi/N
WIN=signal.windows.hann(FFT,sym=False)
GEOM_FILE=BASE/'vendor/notsofar_challenge/utils/mic_array_model.py'
spec=importlib.util.spec_from_file_location('organizer_mics',GEOM_FILE)
geom=importlib.util.module_from_spec(spec)
spec.loader.exec_module(geom)
POS=geom.multichannel_mic_pos_xyz_cm()[:,:2]/100
# A plane wave approaching from +u reaches a mic closer to +u first.
delay=POS@np.stack([np.cos(ANGLE),np.sin(ANGLE)])/343.
STEER=np.exp(2j*np.pi*np.arange(257)[:,None,None]*FS/FFT*delay[None,:,:]).astype('complex64')
CIRC=np.minimum(np.arange(N),N-np.arange(N))
KERNEL=np.exp(5*(np.cos(ANGLE)-1))


def stft(x):
    _,_,v=signal.stft(np.asarray(x,dtype='float32').T,fs=FS,window=WIN,nperseg=FFT,noverlap=FFT-HOP,
                      boundary='zeros',padded=True)
    return np.moveaxis(v,0,1)  # frequency, mic, time


def reconstruct(z):
    _,x=signal.istft(z,fs=FS,window=WIN,nperseg=FFT,noverlap=FFT-HOP,boundary=True)
    return np.clip(np.rint(x[:FS]),-32768,32767).astype('int16')


def envelope(z):
    """Per-band RMS, 25 x 40 ms time bins; independent evaluator reads only these source witnesses."""
    spec=np.abs(z[8:104,:100])**2
    return np.log1p(np.sqrt(spec.reshape(12,8,25,4).mean(axis=(1,3)))).astype('float16')


def voice(vad,x):
    return np.mean([vad.is_speech(fr.tobytes(),FS) for fr in np.ascontiguousarray(x).reshape(-1,320)])


def evidence(z,mics):
    local=z[BAND,:,::2]
    phases=local/np.maximum(np.abs(local),1e-4)
    steering=STEER[BAND][:,mics]
    srp=np.abs(steering.conj().transpose(0,2,1)@phases)**2/len(mics)**2
    # Phase concentration alone also votes on low-power diffuse noise; cap the per-band power contribution.
    amp=np.sqrt((np.abs(local)**2).mean(axis=1))
    weight=np.minimum(amp/(np.median(amp,axis=1,keepdims=True)+8),3)
    peak=srp.max(axis=1)
    hist=np.bincount(srp.argmax(axis=1).ravel(),weights=(weight*peak**3).ravel(),minlength=N)
    hist=(2*hist+np.roll(hist,1)+np.roll(hist,-1))/4
    return hist/(hist.sum()+1e-8)


def direction_vector(hist,k):
    return unit((hist+.015)*np.roll(KERNEL,k)).astype('float32')


def scan(block,vad_primary,vad_secondary):
    mics=CONFIG['primary_mics'];z=stft(block)
    hist=evidence(z,mics)
    first=int(np.argmax(hist))
    allowed=np.roll(CIRC,first)>=CONFIG['minimum_peak_distance_bins']
    second=int(np.argmax(np.where(allowed,hist,-1)))
    primary=block[:,0]
    pvad=voice(vad_primary,primary)
    # Apply the competing steering hypotheses to the same TF cells to produce an acoustic query for the extra source.
    beams=STEER[:,mics,:][:,:,[first,second]].conj().transpose(0,2,1)@z / len(mics)
    phase=z/np.maximum(np.abs(z),1e-4)
    ph=STEER[:,mics,:][:,:,[first,second]].conj().transpose(0,2,1)@phase / len(mics)
    difference=np.abs(ph[:,1])**2-np.abs(ph[:,0])**2
    mask=expit(15*difference)
    mask[:8]=mask[8:16].mean(axis=0);mask[116:]=mask[104:116].mean(axis=0)
    extra_spec=beams[:,1]*mask
    secondary=reconstruct(extra_spec)
    svad=voice(vad_secondary,secondary)
    power=float(np.sum(abs(extra_spec[BAND])**2)/(np.sum(abs(z[BAND,0])**2)+1e-4))
    ratio=float(hist[second]/(hist[first]+hist[second]+1e-8))
    support=float(np.mean(np.mean(mask[BAND]>.70,axis=0)>.12))
    score=ratio*np.sqrt(min(power,1))*np.sqrt(support)
    return dict(angle=[first,second],spatial=np.stack([direction_vector(hist,first),direction_vector(hist,second)]),
                vad=[pvad,svad],detect=score,ratio=ratio,power=power,support=support,
                env=np.stack([envelope(z[:,0]),envelope(extra_spec)])), secondary
