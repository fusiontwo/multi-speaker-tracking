"""Apply PhaseCoder to non-overlapping 250 ms windows while retaining every azimuth class."""
from math import gcd
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from phasecoder_jax import checkpoint_utils,utils

# LOCATA final-release documentation, Table 3. The paper evaluates NAO microphones 1 to 8.
LOCATA_NAO_EIGHT=np.array([[-.028,.030,-.040],[.006,.057,0],[.022,.022,-.046],[-.055,-.024,-.025],
                           [-.031,.023,.042],[-.032,.011,.046],[-.025,-.003,.051],[-.036,-.027,.038]])

def reuse_pilot(directory, target, expected, model_file):
    records=json.loads((directory/'recordings.json').read_text())
    assert len(records)==1
    row=records[0]
    assert all(row[key]==value for key,value in expected.items())
    layout=json.loads((directory/'layout.json').read_text())
    assert layout['model_sha256']==hashlib.sha256(Path(model_file).read_bytes()).hexdigest()
    source=directory/row['output']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==row['sha256']
    with np.load(source) as arrays:
        assert arrays['azimuth'].shape==(row['frames'],38)
    os.link(source,target/row['output'])
    return dict(row,pilot_source=str(directory),pilot_run_sha256=hashlib.sha256((directory/'recordings.json').read_bytes()).hexdigest())

def azimuth_probabilities(net,geometry,pcm,sr,*,fractional_pcm=False):
    x=pcm.astype(np.float32)
    # The publisher's real-WAV Colab option casts scipy.io.wavfile samples directly.
    if fractional_pcm and np.issubdtype(pcm.dtype,np.signedinteger):
        x=x/float(-int(np.iinfo(pcm.dtype).min))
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
