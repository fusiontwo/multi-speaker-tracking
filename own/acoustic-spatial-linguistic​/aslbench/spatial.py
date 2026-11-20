import numpy as np
from scipy.signal import stft

def extract(audio,sr=16000):
    if audio.ndim!=2 or len(audio)<512:raise ValueError('Expected synchronized [samples,mics], at least 512 samples')
    f,t,z=stft(audio.astype(np.float32),fs=sr,window='hann',nperseg=512,
               noverlap=352,nfft=512,boundary=None,padded=False,axis=0)
    x=z.transpose(2,0,1).astype(np.complex64)
    phase=np.angle(x[...,:1]*x[...,1:].conj()); mag=abs(x)
    feat=np.concatenate([np.log(mag+1e-8),np.cos(phase),np.sin(phase)],axis=-1)
    ild=20*np.log10((mag[...,:1]+1e-8)/(mag[...,1:]+1e-8))
    scm=np.einsum('tfm,tfn->fmn',x,x.conj())/len(x)
    return dict(freq=f,times=t,stft=x,features=feat,features_ild=np.concatenate([feat,ild],axis=-1),scm=scm)

def gcc_phat(x,y,max_lag=32):
    n=1<<int(np.ceil(np.log2(len(x)+len(y))))
    cross=np.fft.rfft(x,n)*np.fft.rfft(y,n).conj()
    corr=np.fft.irfft(cross/(abs(cross)+1e-12),n)
    cc=np.concatenate((corr[-max_lag:],corr[:max_lag+1]))
    return int(np.argmax(abs(cc))-max_lag),cc
