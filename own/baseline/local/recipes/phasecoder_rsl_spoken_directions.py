"""Measure direction conditional on speech using the existing 38-class raw posteriors."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from phasecoder_rsl_vad import masks,root

base=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--run',type=Path,default=root/'outputs/phase-rsl-author-axis')
parser.add_argument('--appendix-grid',action='store_true')
parser.add_argument('--output',type=Path,default=base/'evidence/inputs/phase-rsl-spoken-direction.json')
args=parser.parse_args()
folder=args.run
records=json.loads((folder/'recordings.json').read_text())
baseline=json.loads((folder/'webrtc-diagnostic.json').read_text())
assert len(records)==len({r['file'] for r in records})==80
known={(r['file'],r['mode']):r['mask_sha256'] for r in baseline['records']}
angles=np.linspace(-180,180,37) if args.appendix_grid else np.linspace(0,360,37,endpoint=False)
if args.appendix_grid:
    assert np.array_equal(baseline['angle_bins_degrees'],angles)
sums=np.zeros((4,3))
examples=[]
for record in records:
    audio=root/'data/rsl2019-origin'/record['file']
    posterior=folder/record['output']
    assert hashlib.sha256(audio.read_bytes()).hexdigest()==record['raw_sha256']
    assert hashlib.sha256(posterior.read_bytes()).hexdigest()==record['sha256']
    rate,pcm=wavfile.read(audio)
    scores=np.load(posterior)['azimuth']
    assert scores.shape==(record['frames'],38)
    directions=angles[scores[:,:-1].argmax(axis=1)]
    truth=int(audio.stem.split('_')[2])
    errors=np.abs((directions-truth+180)%360-180)
    for mode,mask in enumerate(masks(pcm[:,1:5],rate,len(scores))):
        assert hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()==known[(audio.name,mode)]
        data=errors[mask]
        values=[len(data),sum(data<=10),float(data.sum())]
        sums[mode]+=values
        examples.append(dict(recording=audio.name,mode=mode,active=int(values[0]),within10=int(values[1]),error_sum=values[2]))
report=dict(source=str(folder),recordings=80,angle_bins_degrees=angles.tolist(),all_windows=sum(r['frames'] for r in records),
    method='Argmax of the 37 directional bins, conditional on externally detected speech. No threshold or angle rotation fitted.',
    qualification='The paper does not supply its evaluated frame masks or its treatment of the no-source class.',
    modes=[dict(mode=i,active=int(n),accuracy_10_percent=100*correct/n,MAE_deg=err/n) for i,(n,correct,err) in enumerate(sums)],
    records=examples)
args.output.write_text(json.dumps(report,indent=2)+'\n')
print(report['modes'])
