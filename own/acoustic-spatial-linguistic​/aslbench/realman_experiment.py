"""All static/moving utterances in four declared RealMAN rooms; single-source only."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import soundfile as sf
from scipy import signal
from .common import ROOT, SR, dump, safe_id, progress
from .localization import srp_phat, circular_error, track_angles


def annotation(value, count):
    values = np.array([float(v) for v in str(value).split(',')])
    return np.repeat(values, count) if len(values)==1 else values


def run(args):
    out = Path(args.output)
    data = ROOT/'data/RealMAN'
    plan = json.loads((data/'selection.json').read_text())
    rows = json.loads((data/'selected_manifest.json').read_text())
    if args.limit:
        rows = rows[:args.limit]
    geometry = json.loads((data/'geometry.json').read_text())
    positions = np.asarray(geometry['positions_m'])
    arrays = {'official_9ch': [1,2,3,4,5,6,7,8,0], 'full_32ch': list(range(32))}
    dump(out/'protocol.json', dict(dataset='RealMAN', selection=plan, geometry=geometry,
        expected_recordings=len(rows), arrays=arrays, primary='Azimuth absolute circular error and Recall@10/20 degrees',
        model='SRP-PHAT: 200-3500 Hz, 1024-sample Hann windows, 100-ms hop, 4x GCC interpolation, 2-degree azimuth grid',
        elevation='32ch: -90..90 degrees with 15-degree spacing; planar 9ch assumes zero elevation',
        tracking='Fixed causal circular EMA alpha=0.6, no tuning against test annotations',
        activity='Report both all frames and official baseline direct-path energy VAD (100 ms, log10 spectral energy >= -2.5)',
        annotation_timing='10-Hz annotations indexed as official SSL RecordData.py; frame centers at (i+0.5)/10 seconds',
        scope='Single real moving/static speech source per clip. Not a real multi-speaker mixture or a UMA-16 measurement.',
        decision_rule='All clips in four predeclared rooms; parameters frozen before any real-data score'))
    for row in rows:
        dest = out/safe_id(row['filename'])
        if (dest/'result.json').exists():
            continue
        paths = [data/row['filename'].replace('.flac', f'_CH{ch}.flac') for ch in range(32)]
        channels = []
        rates = []
        for path in paths:
            x, rate = sf.read(path, dtype='float32')
            channels.append(x); rates.append(rate)
        if len(set(rates))!=1 or len({len(x) for x in channels})!=1:
            raise RuntimeError('Unsynchronized RealMAN channel files')
        x = np.stack(channels, axis=1)
        if rates[0]!=SR:
            divisor = np.gcd(rates[0], SR)
            x = signal.resample_poly(x, SR//divisor, rates[0]//divisor, axis=0).astype(np.float32)
        dp, rate = sf.read(data/row['filename'].replace('/ma_noisy_speech/', '/dp_speech/'), dtype='float32')
        if rate!=SR:
            divisor=np.gcd(rate, SR); dp=signal.resample_poly(dp, SR//divisor, rate//divisor)
        count = int(len(x)/SR/.1)
        truth = annotation(row['angle(°)'], count)
        elevation = annotation(row['ele'], count)
        distance = annotation(row['distance'], count)
        n = min(count, len(truth), len(elevation), len(distance), len(dp)//1600)
        if n==0:
            raise RuntimeError('No aligned localization frames')
        frames = dp[:n*1600].reshape(n, 1600)
        energy = np.sum(abs(np.fft.fft(frames, axis=1)[:, :800])**2, axis=1)
        active = np.log10(energy+1e-10)>=-2.5
        conditions, trajectories = {}, {}
        for name, ids in arrays.items():
            started = time.perf_counter()
            prediction = srp_phat(x, positions[ids]) if len(ids)==32 else srp_phat(x[:, ids], positions[ids])
            elapsed = time.perf_counter()-started
            for mode, azimuth in [('framewise', prediction['azimuth']), ('causal_track', track_angles(prediction['azimuth']))]:
                key=name+'_'+mode
                errors=circular_error(azimuth[:n], truth[:n])
                metrics={}
                for label, mask in [('all_frames', np.ones(n, bool)), ('active_frames', active)]:
                    values=errors[mask]
                    metrics[label]=dict(frames=int(mask.sum()),mae=float(values.mean()) if len(values) else None,
                        median=float(np.median(values)) if len(values) else None,
                        recall10=float(np.mean(values<=10)) if len(values) else None,
                        recall20=float(np.mean(values<=20)) if len(values) else None)
                metrics['mean_step_degrees']=float(circular_error(azimuth[1:n],azimuth[:n-1]).mean()) if n>1 else None
                metrics['mean_reference_step_degrees']=float(circular_error(truth[1:n],truth[:n-1]).mean()) if n>1 else None
                conditions[key]=dict(metrics=metrics,seconds=elapsed,rtf=elapsed/(len(x)/SR),
                    cost_note='SRP inference only; causal smoothing shares these same frame scores')
                trajectories[key]=azimuth[:n]
        dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/'trajectory.npz',truth_azimuth=truth[:n],truth_elevation=elevation[:n],truth_distance=distance[:n],
            active=active,time=(np.arange(n)+.5)/10,**trajectories)
        dump(dest/'result.json',dict(session=row['filename'],split=row['split'],room=row['room'],state=row['state'],
            speaker=row['speaker'],audio_seconds=len(x)/SR,frames_used=n,audio_frame_count=count,annotation_frame_count=len(truth),
            annotation_frame_difference=count-len(truth),distance_mean_m=float(distance[:n].mean()),
            elevation_mean_degrees=float(elevation[:n].mean()),conditions=conditions))
        progress('RealMAN',session=row['filename'],event='done')
    completed=sum((out/safe_id(r['filename'])/'result.json').exists() for r in rows)
    if completed!=len(rows):
        raise RuntimeError('Incomplete declared RealMAN room strata')
    dump(out/'completion.json',dict(status='completed',expected=len(rows),completed=completed))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--limit',type=int)
    run(p.parse_args())
