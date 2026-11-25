"""Run the released localizer on every available LOCATA task 1/2 NAO frame."""
import argparse
import hashlib
import json
from pathlib import Path
from math import gcd

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from phasecoder_jax import checkpoint_utils, phasecoder_model, utils

# LOCATA final-release documentation, Table 3. PhaseCoder uses microphones 1 through 8.
COORD=np.array([[-.028,.030,-.040],[.006,.057,0],[.022,.022,-.046],[-.055,-.024,-.025],
                [-.031,.023,.042],[-.032,.011,.046],[-.025,-.003,.051],[-.036,-.027,.038]])
parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
parser.add_argument('--pilot',action='store_true')
args=parser.parse_args()
root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
corpus=root/'data/locata'
manifest=json.loads((corpus/'manifest.json').read_text())
records=sorted((e for e in manifest if e['file'].endswith('/audio_array_benchmark2.wav')),key=lambda e:e['file'])
if args.pilot:records=records[:1]
args.output.mkdir(parents=True,exist_ok=False)
net=checkpoint_utils.load_model()
geometry=phasecoder_model.arbitrary_mic_geometry_embeddings(COORD)
results=[]
for row in records:
    source=corpus/row['file']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==row['sha256']
    sr,pcm=wavfile.read(source)
    assert pcm.ndim==2 and pcm.shape[1]==12
    x=pcm[:,:8].astype(np.float32)
    if np.issubdtype(pcm.dtype,np.integer):
        x/=float(-int(np.iinfo(pcm.dtype).min))
    common=gcd(sr,16000)
    x=resample_poly(x,16000//common,sr//common,axis=0)
    n=len(x)//4000
    frames=x[:n*4000].reshape(n,4000,8)
    probs=[]
    for start in range(0,n,8):
        batch=frames[start:start+8]
        padded=np.pad(batch,[(0,8-len(batch)),(0,0),(0,0)])
        pred=checkpoint_utils.eval_step(net,utils.get_mag_phase_features(padded),geometry)[0]
        probs.extend(np.asarray(pred)[:len(batch)])
    output=args.output/('-'.join(source.relative_to(corpus).parts[:3])+'.npz')
    np.savez_compressed(output,azimuth=np.stack(probs))
    results.append(dict(source=row['file'],input_sha256=row['sha256'],frames=n,channels=list(range(8)),
                        output=output.name,sha256=hashlib.sha256(output.read_bytes()).hexdigest()))
    (args.output/'recordings.json').write_text(json.dumps(results,indent=2)+'\n')
    print(row['file'],n,flush=True)
