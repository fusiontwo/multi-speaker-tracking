"""Run the located NAO recording and compare predictions to the authors' plotted angular outputs."""
import argparse
import hashlib
import json
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from phasecoder_jax import checkpoint_utils,phasecoder_model
from phasecoder_frames import azimuth_probabilities, LOCATA_NAO_EIGHT

parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
parser.add_argument('--plot-clock',action='store_true')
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
if args.plot_clock:
    args.output.mkdir(exist_ok=False, parents=True)
    original = pcm[:, :8].astype('float32')
    if pcm.dtype.kind == 'i':
        original /= float(-int(np.iinfo(pcm.dtype).min))
    common = gcd(sr, 16000)
    wave = resample_poly(original, 16000 // common, sr // common, axis=0)
    vad_row = next(a for a in records if a['file'] == str(pick.parent / 'VAD_benchmark2_talker4.txt'))
    vad_file = folder / vad_row['file']
    assert hashlib.sha256(vad_file.read_bytes()).hexdigest() == vad_row['sha256']
    vad = np.loadtxt(vad_file, skiprows=1, dtype='uint8')
    assert len(vad) == len(pcm) and np.isin(vad, [0, 1]).all()
    ticks = figure['x_ticks_px']
    pixel_seconds = 25 / (ticks[-1] - ticks[0])
    points = [p for p in figure['published_model_points']
              if abs(p['time_s'] - .16 * round(p['time_s'] / .16)) <= pixel_seconds]
    times = np.array([round(p['time_s'] / .16) * 2560 for p in points])
    assert len(points) == len(set(times.tolist())) == 51
    expected = np.array([p['degrees'] for p in points])
    angles = np.linspace(-180, 180, 37)
    scores, outputs = {}, {}
    for anchor, offset in [('beginning', 0), ('midpoint', -2000), ('end', -4000)]:
        starts = times + offset
        assert min(starts) >= 0 and max(starts) + 4000 <= len(wave)
        windows = np.stack([wave[start:start + 4000] for start in starts])
        # Already sampled at 16 kHz. The release frontend processes each 4000-sample window independently.
        probabilities = azimuth_probabilities(model, geometry, windows.reshape(-1, 8), 16000)
        predictions = angles[probabilities[:, :37].argmax(axis=1)]
        errors = np.abs((predictions - expected + 180) % 360 - 180)
        no_source = probabilities.argmax(axis=1) == 37
        by_point = []
        for i, (pt, start) in enumerate(zip(points, starts)):
            lo, hi = round(int(start) * sr / 16000), round((int(start) + 4000) * sr / 16000)
            by_point.append(dict(time_s=pt['time_s'], grid_time_s=float(times[i]/16000),
                                 published_deg=pt['degrees'], observed_deg=float(predictions[i]), no_source=bool(no_source[i]),
                                 vad_at_grid=int(vad[round(int(times[i])*sr/16000)]), speech_fraction=float(vad[lo:hi].mean())))
        scores[anchor] = dict(mean_abs_deg=float(errors.mean()), within_plot_precision=int((errors < .2).sum()),
                              within_one_class=int((errors < 10.2).sum()), no_source=int(no_source.sum()), paired_points=by_point)
        outputs[anchor] = probabilities
    out = args.output / 'probabilities.npz'
    np.savez_compressed(out, **outputs)
    report = dict(audio=row, vad=vad_row, points=len(points), all_digitized_points=len(figure['published_model_points']),
                  horizontal_pixel_seconds=pixel_seconds, hop_s=.16, window_s=.25, scores=scores,
                  model_source_sha256=hashlib.sha256(Path(phasecoder_model.__file__).read_bytes()).hexdigest(),
                  posterior_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
    (args.output/'recordings.json').write_text(json.dumps(report, indent=2)+'\n')
    print({key:{k:v for k,v in value.items() if k!='paired_points'} for key,value in scores.items()}, flush=True)
    raise SystemExit(0)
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
