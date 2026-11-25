"""Test the two documented angular grids against known acoustic propagation, outside LOCATA and RSL."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from phasecoder_jax import checkpoint_utils, phasecoder_model
from phasecoder_frames import azimuth_probabilities

parser = argparse.ArgumentParser()
parser.add_argument('output',type=Path)
args = parser.parse_args()
root = (Path(__file__).resolve().parents[1]/'.artifacts').resolve()
args.output.mkdir(parents=True,exist_ok=False)
dry = min((root/'data/arraydps/wsj0/si_dt_05').rglob('*.wav'))
rate, pcm = wavfile.read(dry)
assert pcm.ndim==1 and pcm.dtype==np.int16 and rate==16000
signal = pcm.astype(np.float32)/32768.
length = len(signal)//4000
windows = np.argsort(-np.mean(signal[:length*4000].reshape(-1,4000)**2,axis=1),kind='stable')[:4]
assert len(windows)==4
oversampling = 16
up = resample_poly(signal,oversampling,1)
coords = np.array([[.0243,.0243,.0241],[.0243,-.0243,-.0241],[-.0243,.0243,-.0241],[-.0243,-.0243,.0241]])
geometry = phasecoder_model.arbitrary_mic_geometry_embeddings(coords)
model = checkpoint_utils.load_model()
grids = {'notebook':np.linspace(0,360,37,endpoint=False),'appendix_signed':np.linspace(-180,180,37)}
rows = []
request = np.arange(len(signal))*oversampling
for direction in range(0,360,45):
    theta = np.deg2rad(direction)
    source = np.array([1.5*np.cos(theta),1.5*np.sin(theta),0.])
    distance = np.linalg.norm(coords-source[None,:],axis=1)
    delays = (distance-distance.min())*rate/343.
    mic = np.stack([np.interp(request-delay*oversampling,np.arange(len(up)),up,left=0,right=0)*1.5/d
                    for d,delay in zip(distance,delays)],axis=1).astype(np.float32)
    clips = np.concatenate([mic[k*4000:(k+1)*4000] for k in windows])
    probs = azimuth_probabilities(model,geometry,clips,rate)
    assert probs.shape==(4,38)
    path = args.output/f'{direction}.npz'
    np.savez_compressed(path,azimuth=probs,waveforms=clips.reshape(4,4000,4),delay_samples=delays)
    peak = probs[:,:-1].argmax(1)
    result = {name:dict(degrees=(grid[peak]%360).tolist(),error_degrees=np.abs((grid[peak]-direction+180)%360-180).tolist()) for name,grid in grids.items()}
    rows.append(dict(direction=direction,delay_samples=delays.tolist(),classes=probs.argmax(1).tolist(),angular_classes=peak.tolist(),
                     scoring=result,output_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
report = dict(dry=str(dry.relative_to(root)),dry_sha256=hashlib.sha256(dry.read_bytes()).hexdigest(),
              rate=rate,mic_positions_m=coords.tolist(),source_distance_m=1.5,sound_speed_m_per_s=343,
              geometry_source_sha256=hashlib.sha256(Path(phasecoder_model.__file__).read_bytes()).hexdigest(),
              windows=windows.tolist(),waveform_units='floating-point fraction of full scale',
              all_32_window_conditional_MAE={name:float(np.mean([r['scoring'][name]['error_degrees'] for r in rows])) for name in grids},
              no_source_windows=sum(i==37 for r in rows for i in r['classes']),items=rows)
(args.output/'recordings.json').write_text(json.dumps(report,indent=2)+'\n')
print(report['all_32_window_conditional_MAE'],report['no_source_windows'],flush=True)
