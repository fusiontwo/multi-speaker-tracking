"""Run the released localizer on every available LOCATA task 1/2 NAO frame."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from phasecoder_frames import azimuth_probabilities, reuse_pilot, LOCATA_NAO_EIGHT

import numpy as np
from scipy.io import wavfile
from phasecoder_jax import checkpoint_utils, phasecoder_model, utils

from phasecoder_locata_geometry import tracked_geometry

parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
parser.add_argument('--pilot',action='store_true')
parser.add_argument('--fractional-pcm',action='store_true')
parser.add_argument('--tracked-microphones',action='store_true')
parser.add_argument('--reuse-pilot',type=Path)
args=parser.parse_args()
root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
corpus=root/'data/locata'
manifest=json.loads((corpus/'manifest.json').read_text())
input_hashes={entry['file']:entry['sha256'] for entry in manifest}
records=sorted((e for e in manifest if e['file'].endswith('/audio_array_benchmark2.wav')),key=lambda e:e['file'])
if args.pilot:records=records[:1]
args.output.mkdir(parents=True,exist_ok=False)
(args.output/'command.json').write_text(json.dumps(dict(python=sys.executable,argv=sys.argv,pilot=args.pilot,
    fractional_pcm=args.fractional_pcm,tracked_microphones=args.tracked_microphones,reused_pilot=str(args.reuse_pilot) if args.reuse_pilot else None,
    manifest_sha256=hashlib.sha256((corpus/'manifest.json').read_bytes()).hexdigest()),indent=2)+'\n')
net=checkpoint_utils.load_model()
geometry=phasecoder_model.arbitrary_mic_geometry_embeddings(LOCATA_NAO_EIGHT)
results=[]
for row in records:
    source=corpus/row['file']
    assert hashlib.sha256(source.read_bytes()).hexdigest()==row['sha256']
    identity=dict(source=row['file'], input_sha256=row['sha256'], channels=list(range(8)), fractional_pcm=args.fractional_pcm)
    if args.tracked_microphones:
        pose=source.with_name('position_array_benchmark2.txt')
        geometry,identity['tracked_geometry']=tracked_geometry(pose,input_hashes[str(pose.relative_to(corpus))])
    if not results and args.reuse_pilot:
        original=json.loads((args.reuse_pilot/'command.json').read_bytes())
        assert original.get('tracked_microphones',False)==args.tracked_microphones
        results.append(reuse_pilot(args.reuse_pilot,args.output,identity,phasecoder_model.__file__))
        continue
    sr,pcm=wavfile.read(source)
    assert pcm.ndim==2 and pcm.shape[1]==12
    probs=azimuth_probabilities(net,geometry,pcm[:,:8],sr,fractional_pcm=args.fractional_pcm)
    n=len(probs)
    output=args.output/('-'.join(source.relative_to(corpus).parts[:3])+'.npz')
    np.savez_compressed(output,azimuth=probs)
    results.append(dict(**identity,frames=n,
                        output=output.name,sha256=hashlib.sha256(output.read_bytes()).hexdigest()))
    (args.output/'recordings.json').write_text(json.dumps(results,indent=2)+'\n')
    print(row['file'],n,flush=True)
