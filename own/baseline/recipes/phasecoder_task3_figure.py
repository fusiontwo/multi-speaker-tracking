"""Run the located NAO recording and compare predictions to the authors' plotted angular outputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from phasecoder_jax import checkpoint_utils,phasecoder_model
from phasecoder_frames import azimuth_probabilities, LOCATA_NAO_EIGHT

parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
args=parser.parse_args()
base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
figure=json.loads((base/'evidence/inputs/phase-figure4.json').read_text())
best,runner=figure['candidates_by_ground_truth_only'][:2]
assert best['mean_abs_deg']<2 and runner['mean_abs_deg']>20
folder=root/'data/phase-locata-task3'
pick=Path(best['file'])
receipt=folder/(pick.parts[0]+'-'+pick.parts[2]+'.json')
records=json.loads(receipt.read_text())
row=next(a for a in records if a['file']==str(pick.parent/'audio_array_benchmark2.wav'))
wav=folder/row['file']
assert hashlib.sha256(wav.read_bytes()).hexdigest()==row['sha256']
sr,pcm=wavfile.read(wav)
assert pcm.shape[1]==12 and pcm.dtype.kind in 'if'
if pcm.dtype.kind=='f':
    assert np.isfinite(pcm).all() and np.abs(pcm).max()<=1
geometry=phasecoder_model.arbitrary_mic_geometry_embeddings(LOCATA_NAO_EIGHT)
model=checkpoint_utils.load_model()
probs=azimuth_probabilities(model,geometry,pcm[:,:8],sr,fractional_pcm=True)
args.output.mkdir(exist_ok=False,parents=True)
out=args.output/'probabilities.npz'
np.savez_compressed(out,azimuth=probs)
grids={'release_notebook':np.linspace(0,360,37,endpoint=False),'appendix_signed':np.linspace(-180,180,37)}
matched=[]
for pt in figure['published_model_points']:
    # Fixed 250 ms non-overlapping Table 1 frame containing the plotted time.
    j=int(pt['time_s']/.25)
    assert j<len(probs)
    index=int(probs[j,:-1].argmax())
    trial={k:float(grid[index]%360) for k,grid in grids.items()}
    matched.append(dict(paper_time=pt['time_s'],paper_degrees=pt['degrees'],window=j,no_source=bool(probs[j].argmax()==37),ours=trial))
stats={}
for key in grids:
    err=np.array([abs((p['ours'][key]-p['paper_degrees']+180)%360-180) for p in matched])
    stats[key]=dict(mean_abs_deg=float(err.mean()),within_digitization_precision=int((err<.2).sum()),
                    within_one_class=int((err<10.2).sum()))
result=dict(audio=row,codec_dtype=str(pcm.dtype),sample_rate=sr,frames=len(probs),single_250ms_window_step_s=.25,
            model_source_sha256=hashlib.sha256(Path(phasecoder_model.__file__).read_bytes()).hexdigest(),
            posterior_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),points=len(matched),scores=stats,
            no_source_among_matched=sum(p['no_source'] for p in matched),paired_points=matched)
(args.output/'recordings.json').write_text(json.dumps(result,indent=2)+'\n')
print(stats,result['no_source_among_matched'],flush=True)
