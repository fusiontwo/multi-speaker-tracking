"""Spatial analysis operators. Geometry-free features do not imply DOA ground truth."""
import numpy as np
from scipy.signal import stft

def spectrum(audio,sr,n_fft=1024,hop=256):
    x=np.asarray(audio)
    if x.ndim!=2 or len(x)<n_fft:raise ValueError('Expected [sample, channel] long enough for STFT')
    _,_,z=stft(x.T,fs=sr,window='hann',nperseg=n_fft,noverlap=n_fft-hop,nfft=n_fft,boundary=None,padded=False)
    return z # C,F,T

def ipd(z,reference=0):
    if z.shape[0]<2:raise ValueError('Mono has no spatial phase difference')
    return np.angle(z[np.arange(len(z))!=reference]*z[reference].conj())

def ild(z,reference=0,epsilon=1e-10):
    if z.shape[0]<2:raise ValueError('Mono has no interchannel level difference')
    return 20*np.log10((np.abs(z[np.arange(len(z))!=reference])+epsilon)/(np.abs(z[reference])+epsilon))

def scm(z,mask=None,epsilon=1e-10):
    if z.ndim!=3:raise ValueError('Expected C,F,T')
    if mask is None:mask=np.ones(z.shape[1:])
    if mask.shape!=z.shape[1:] or np.any(mask<0):raise ValueError('Invalid nonnegative F,T mask')
    return np.einsum('cft,dft,ft->fcd',z,z.conj(),mask)/(mask.sum(-1)[:,None,None]+epsilon)

def souden_mvdr(z,target_mask,noise_mask,reference=0,diagonal_loading=1e-6):
    """Analysis utility, not asserted to replace MCA's upstream MVDR implementation."""
    c=z.shape[0]
    if c<2:raise ValueError('At least two channels required')
    rs,rn=scm(z,target_mask),scm(z,noise_mask)
    loading=diagonal_loading*np.maximum(np.trace(rn,axis1=-2,axis2=-1).real/c,1e-10)
    rn=rn+loading[:,None,None]*np.eye(c)
    v=np.linalg.solve(rn,rs);den=np.trace(v,axis1=-2,axis2=-1)
    w=v[:,:,reference]/(den[:,None]+1e-10)
    return np.einsum('fc,cft->ft',w.conj(),z),w

def gcc_phat(audio,sr,reference=0,max_lag_samples=None):
    """TDOA estimate in seconds; never relabeled as angle without geometry."""
    n=2**int(np.ceil(np.log2(2*len(audio)-1)));X=np.fft.rfft(audio,n=n,axis=0);out=[]
    for c in range(audio.shape[1]):
        if c==reference:continue
        cross=X[:,c]*X[:,reference].conj();corr=np.fft.irfft(cross/(np.abs(cross)+1e-12),n=n)
        limit=n//2-1 if max_lag_samples is None else max_lag_samples
        if not 0<limit<n//2:raise ValueError('Invalid lag bound')
        cropped=np.r_[corr[-limit:],corr[:limit+1]];out.append((np.argmax(cropped)-limit)/sr)
    return np.asarray(out)
