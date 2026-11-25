"""Show the effect of the publisher's real-WAV cast on a single physically identical PCM excerpt."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from phasecoder_jax import checkpoint_utils,phasecoder_model,utils
from phasecoder_frames import azimuth_probabilities

root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
file=root/'data/rsl2019-origin/test_100_140_t1.wav'
sr,data=wavfile.read(file)
assert sr==48000 and data.shape[1]==6 and data.dtype==np.int16
length=sr//4
channels=data[:len(data)//length*length,1:5].reshape(-1,length,4)
# Select a speech-bearing probe by raw energy before observing any predictions.
ix=int(np.mean(channels.astype(np.float32)**2,axis=(1,2)).argmax())
clip=channels[ix]
coord=np.array([[-.032,0,0],[0,-.032,0],[.032,0,0],[0,.032,0]])
geometry=phasecoder_model.arbitrary_mic_geometry_embeddings(coord)
net=checkpoint_utils.load_model()
probes={}
for name,pcm in [('previous-unit-range',clip.astype(np.float32)/32768),('colab-wav-cast',clip)]:
    pred=azimuth_probabilities(net,geometry,pcm,sr)[0]
    probes[name]=dict(peak_bin=int(pred.argmax()),no_source_probability=float(pred[-1]),probabilities=pred.tolist())
dest=root/'outputs/phase-real-wav-cast.json'
dest.write_text(json.dumps(dict(file=file.name,sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
    start_sample=ix*length,sample_rate=sr,samples=length,probes=probes),indent=2)+'\n')
print({name:(d['peak_bin'],d['no_source_probability']) for name,d in probes.items()})
