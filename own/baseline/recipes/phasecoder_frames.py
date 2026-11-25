"""Apply PhaseCoder to non-overlapping 250 ms windows while retaining every azimuth class."""
from math import gcd
import numpy as np
from scipy.signal import resample_poly
from phasecoder_jax import checkpoint_utils,utils

def azimuth_probabilities(net,geometry,pcm,sr):
    x=pcm.astype(np.float32)
    if np.issubdtype(pcm.dtype,np.integer):
        x/=float(-int(np.iinfo(pcm.dtype).min))
    common=gcd(sr,16000)
    x=resample_poly(x,16000//common,sr//common,axis=0)
    n=len(x)//4000
    frames=x[:n*4000].reshape(n,4000,x.shape[1])
    probs=[]
    for start in range(0,n,8):
        batch=frames[start:start+8]
        padded=np.pad(batch,[(0,8-len(batch)),(0,0),(0,0)])
        pred=checkpoint_utils.eval_step(net,utils.get_mag_phase_features(padded),geometry)[0]
        probs.extend(np.asarray(pred)[:len(batch)])
    return np.stack(probs)
