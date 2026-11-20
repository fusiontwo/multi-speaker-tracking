"""Geometry-free measured delay/RTF diagnostics and the existing public GSS backend."""
import time
import numpy as np
from scipy import signal

SR=16000


def stft(x):
    _,_,z=signal.stft(np.asarray(x).T,fs=SR,nperseg=512,noverlap=384,boundary="zeros",padded=True)
    return z.transpose(1,0,2) # frequency, microphone, time


def istft(z,length):
    _,y=signal.istft(z,fs=SR,nperseg=512,noverlap=384,boundary=True)
    return np.asarray(y[:length],dtype=np.float32)


def calibration(x):
    t=time.perf_counter();z=stft(x)
    r=np.einsum('fmt,fnt->fmn',z,z.conj(),optimize=True)/z.shape[-1]
    _,v=np.linalg.eigh(r)
    a=v[:,:,-1]
    ref=a[:,0:1]
    a=a*np.exp(-1j*np.angle(ref))/np.maximum(np.abs(ref),.05)
    delays=[0.]
    nfft=2048
    frames=np.stack([x[j:j+1024] for j in range(0,len(x)-1023,512)])
    f=np.fft.rfft(frames*np.hanning(1024)[None,:,None],n=nfft,axis=1)
    band=(np.fft.rfftfreq(nfft,1/SR)>=300)&(np.fft.rfftfreq(nfft,1/SR)<=3500)
    for ch in range(1,x.shape[1]):
        c=np.mean(f[:,:,ch]*f[:,:,0].conj(),axis=0);c/=np.maximum(np.abs(c),1e-20);c[~band]=0
        cc=np.fft.irfft(c,n=nfft);v=np.r_[cc[-12:],cc[:13]];k=int(np.argmax(np.abs(v)))
        delta=0.
        if 0<k<len(v)-1:
            q=np.abs(v);den=q[k-1]-2*q[k]+q[k+1]
            if abs(den)>1e-20:delta=float(np.clip(.5*(q[k-1]-q[k+1])/den,-.5,.5))
        delays.append(k-12+delta)
    return dict(rtf=a,delays=np.asarray(delays),seconds=time.perf_counter()-t)


def delay_sum(x,delays):
    t=time.perf_counter();z=stft(x)
    phase=np.exp(2j*np.pi*np.fft.rfftfreq(512,1/SR)[:,None]*np.asarray(delays)[None,:]/SR)
    y=np.einsum('fm,fmt->ft',phase,z)/x.shape[1]
    return istft(y,len(x)),time.perf_counter()-t


def measured_mvdr(x,rtf):
    """Known target RTF from disjoint calibration; mixture covariance, no GT test mask."""
    t=time.perf_counter();z=stft(x);m=x.shape[1]
    r=np.einsum('fmt,fnt->fmn',z,z.conj(),optimize=True)/z.shape[-1]
    load=1e-3*np.trace(r,axis1=1,axis2=2).real/m+1e-12
    r+=load[:,None,None]*np.eye(m)[None]
    q=np.linalg.solve(r,rtf[...,None])[...,0]
    den=np.einsum('fm,fm->f',rtf.conj(),q).real
    w=q/np.maximum(den[:,None],1e-12)
    y=np.einsum('fm,fmt->ft',w.conj(),z)
    return istft(y,len(x)),time.perf_counter()-t


def gss_extract(x,segments,target,start,end,context=5.,iterations=20):
    import cupy as cp
    from gss.core import GSS,Beamformer
    from gss.core.stft_module import stft as gstft,istft as gistft
    from gss.utils.data_utils import activity_time_to_frequency
    cp.cuda.Stream.null.synchronize();t=time.perf_counter()
    lo=max(0,round((start-context)*SR));hi=min(len(x),round((end+context)*SR))
    relevant=[s for s in segments if s['end']*SR>lo and s['start']*SR<hi]
    speakers=sorted(set(s['speaker'] for s in relevant)|{target})
    acts=np.zeros((len(speakers)+1,hi-lo),bool);acts[-1]=True
    for s in relevant:
        a=max(0,round(s['start']*SR)-lo);b=min(hi-lo,round(s['end']*SR)-lo)
        acts[speakers.index(s['speaker']),a:b]=1
    af=activity_time_to_frequency(acts,stft_window_length=1024,stft_shift=256,stft_fading=True,stft_pad=True)
    obs=gstft(cp.asarray(x[lo:hi].T),size=1024,shift=256,fading=True)
    masks=GSS(iterations=iterations,iterations_post=1)(obs,af)
    k=speakers.index(target)
    estimate=Beamformer(postfilter=None)(obs,target_mask=masks[k],distortion_mask=cp.sum(masks,axis=0)-masks[k])
    y=gistft(estimate,size=1024,shift=256,fading=True)
    if hasattr(y,'get'):y=y.get()
    y=np.asarray(y).ravel()[round(start*SR)-lo:round(end*SR)-lo]
    cp.cuda.Stream.null.synchronize();cost=time.perf_counter()-t
    if not np.isfinite(y).all():raise RuntimeError('GSS returned nonfinite samples')
    return y.astype(np.float32),cost
