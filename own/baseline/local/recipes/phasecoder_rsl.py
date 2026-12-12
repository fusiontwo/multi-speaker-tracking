"""Decode all official RSL2019 test recordings using documented raw microphone channels."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.io import wavfile
from phasecoder_jax import checkpoint_utils,phasecoder_model
from phasecoder_frames import azimuth_probabilities, reuse_pilot
from phasecoder_rsl_geometry import microphone_positions

parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
parser.add_argument('--pilot',action='store_true')
parser.add_argument('--odas-frame',action='store_true')
parser.add_argument('--fractional-pcm',action='store_true')
parser.add_argument('--reuse-pilot',type=Path)
args=parser.parse_args()
root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
raw=root/'data/rsl2019-origin'
manifest=json.loads((raw/'manifest.json').read_text())
assert manifest['archive_md5']=='dd52ddd1fd51211cbe4919e9ecf7b401' and len(manifest['files'])==80
args.output.mkdir(exist_ok=False,parents=True)
run = dict(python=sys.executable, argv=sys.argv, manifest_sha256=hashlib.sha256((raw/'manifest.json').read_bytes()).hexdigest(),
           pilot=args.pilot, reused_pilot=str(args.reuse_pilot) if args.reuse_pilot else None,
           fractional_pcm=args.fractional_pcm, odas_frame=args.odas_frame)
(args.output/'command.json').write_text(json.dumps(run,indent=2)+'\n')
coord=microphone_positions(args.output,args.odas_frame)
net=checkpoint_utils.load_model()
geometry=phasecoder_model.arbitrary_mic_geometry_embeddings(coord)
rows=[]
for m in sorted(manifest['files'],key=lambda r:r['member'])[:1 if args.pilot else 80]:
    audio=raw/Path(m['member']).name
    assert hashlib.sha256(audio.read_bytes()).hexdigest()==m['sha256']
    if not rows and args.reuse_pilot:
        assert (args.reuse_pilot/'array-geometry.json').read_bytes()==(args.output/'array-geometry.json').read_bytes()
        rows.append(reuse_pilot(args.reuse_pilot,args.output,dict(file=audio.name,raw_sha256=m['sha256'],
                    channels=[1,2,3,4],fractional_pcm=args.fractional_pcm),phasecoder_model.__file__))
        continue
    sr,pcm=wavfile.read(audio)
    assert pcm.ndim==2 and pcm.shape[1]==6
    probs=azimuth_probabilities(net,geometry,pcm[:,1:5],sr,fractional_pcm=args.fractional_pcm)
    dest=args.output/(audio.stem+'.npz')
    np.savez_compressed(dest,azimuth=probs)
    rows.append(dict(file=audio.name,raw_sha256=m['sha256'],channels=[1,2,3,4],frames=len(probs),fractional_pcm=args.fractional_pcm,
                     output=dest.name,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    (args.output/'recordings.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(audio.name,len(probs),flush=True)
