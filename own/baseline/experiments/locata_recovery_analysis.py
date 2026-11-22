"""Measure cross-corpus signal recovery against the original LOCATA playback signals."""
import argparse
import hashlib
import importlib.metadata
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from pystoi import stoi
from scipy.optimize import linear_sum_assignment
from scipy.signal import resample_poly

from evaluation.io import digest, read_jsonl, write_jsonl
from evaluation.locata import angular_error, seconds, source_coordinates, table
from experiments.locata_recovery import CONFIG, DATA, OUT


def delay_from_labels(source, array):
    source, array = np.asarray(source), np.asarray(array)
    if source.shape != array.shape or not all(np.isin(a,[0,1]).all() for a in (source,array)):
        raise ValueError('Invalid paired VAD tracks')
    # Shape and edge direction must agree; padded endpoints are not recorded transitions.
    edges = [np.flatnonzero(np.diff(track.astype(int)))+1 for track in (source,array)]
    if not len(edges[0]) or len(edges[0]) != len(edges[1]) or not np.array_equal(source[edges[0]],array[edges[1]]):
        raise ValueError('Unmatched source and array VAD transitions')
    delta = edges[1]-edges[0]
    delay = int(np.rint(np.median(delta)))
    return delay, max(abs(delta-delay)).item()


def shifted(source, delay):
    if abs(delay) >= len(source):
        raise ValueError('Invalid registration delay')
    dst = np.zeros_like(source)
    if delay >= 0:
        dst[delay:] = source[:len(source)-delay]
    else:
        dst[:len(source)+delay] = source[-delay:]
    return resample_poly(dst,1,6)


def estoi(r, x):
    if r.shape != x.shape or not np.isfinite(x).all() or not np.isfinite(r).all():
        raise ValueError('Nonfinite or unaligned waveform')
    # pystoi emits a sentinel for too few surviving STFT frames.
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        value = float(stoi(r, x, 8000, extended=True))
    if not np.isfinite(value) or abs(value) > 1.000001:
        raise ValueError('Invalid eSTOI score')
    return value


def score(session):
    path = Path(session['recordings'][0]['audio_paths'][0])
    folder, run_dir = path.parent, OUT/session['session']
    run = json.loads((run_dir/'run.json').read_text())
    acquisition = {x['path']:x['sha256'] for split in json.loads((DATA/'acquisition.json').read_text())
                   for x in split['members']}
    def verified(p):
        if digest(p) != acquisition[str(p)]:
            raise ValueError(f'LOCATA member checksum mismatch: {p}')
        return p
    audio, sr = sf.read(verified(path),always_2d=True,dtype='float32')
    times = seconds(table(verified(folder/'audio_array_timestamps_benchmark2.txt')))
    if sr != 48000 or len(times) != len(audio) or np.max(abs(times-times[0]-np.arange(len(times))/sr)) > 1e-6:
        raise ValueError('Unexpected array timebase')
    channels = run['channels']
    array = table(verified(folder/'position_array_benchmark2.txt'))
    xyz = array[[f'mic{c+1}_{axis}' for c in channels for axis in 'xyz']].to_numpy().reshape(-1,len(channels),3)
    if not np.allclose(xyz,xyz[:1],atol=1e-9,rtol=0):
        raise ValueError('Expected static array')
    raw = resample_poly(audio[:,channels[0]],1,6).astype(float)
    sources = sorted(folder.glob('audio_source_*.wav'))
    if len(sources) != run['num_sources']:
        raise ValueError('Unexpected source count')
    estimates = []
    output_hashes = {}
    for i in range(len(sources)):
        wav = run_dir/f'trial0_reference_s{i}.wav'
        x, rate = sf.read(wav)
        if rate != 8000 or x.shape != raw.shape:
            raise ValueError('Invalid reference-channel reconstruction')
        estimates.append(x)
        output_hashes[wav.name] = digest(wav)
    refs, rows = [], []
    for source in sources:
        key = source.stem.removeprefix('audio_source_')
        dry, rate = sf.read(verified(source))
        st = seconds(table(verified(folder/f'audio_source_timestamps_{key}.txt')))
        if rate != sr or dry.shape != (len(times),) or not np.allclose(st,times,atol=1e-6,rtol=0):
            raise ValueError('Unexpected source timebase')
        activity = [table(verified(folder/f'VAD_{track}_{key}.txt')).iloc[:,0].to_numpy()
                    for track in ('source','benchmark2')]
        delay, residual = delay_from_labels(*activity)
        refs.append([shifted(dry, delay+d) for d in (0,-240,240)])
        pos = table(verified(folder/f'position_source_{key}.txt'))[['x','y','z']].to_numpy()
        if not np.allclose(pos,pos[:1],atol=1e-9,rtol=0):
            raise ValueError('Expected static source')
        rows.append(dict(session=session['session'],split=session['split'],speaker=key,
                         source_count=len(sources),vad_seconds=float(activity[1].sum()/sr),
                         delay_samples=delay, max_edge_residual_samples=residual,
                         **source_coordinates(pos[0],xyz[0])))
    scores = np.array([[estoi(ref[0],x) for x in estimates] for ref in refs])
    ref_ids, out_ids = linear_sum_assignment(-scores)
    for i,j in zip(ref_ids,out_ids):
        row = rows[i]
        row['nearest_azimuth_gap_degrees'] = min(float(angular_error(row['azimuth_degrees'],r['azimuth_degrees']))
                                                 for k,r in enumerate(rows) if i != k)
        row['assigned_output'] = int(j)
        for offset,ref in zip(('','_minus5ms','_plus5ms'),refs[i]):
            row['raw'+offset] = estoi(ref,raw)
            row['arraydps'+offset] = estoi(ref,estimates[j])
            row['gain'+offset] = row['arraydps'+offset]-row['raw'+offset]
    return rows, dict(session=session['session'], assignment_matrix=scores.tolist(),
                      sources=[r['speaker'] for r in rows], output_hashes=output_hashes,
                      run_sha256=digest(run_dir/'run.json'), **run['measurements'][0])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--session', help='Validate a finished session without updating aggregate evidence')
    args=parser.parse_args()
    sessions=read_jsonl(OUT/'sessions.jsonl')
    if args.session:
        print(json.dumps(score(next(s for s in sessions if s['session']==args.session))[0],indent=2))
        return
    ledger=read_jsonl(OUT/'completed_runs.jsonl')
    if len(ledger)!=len(sessions) or {s['session'] for s in sessions}!={x['session'] for x in ledger}:
        raise ValueError('Missing completed inference')
    if any(x['run_sha256'] != digest(OUT/x['session']/'run.json') for x in ledger):
        raise ValueError('Separation outputs changed')
    rows, audits=[],[]
    for s in sessions:
        data, audit = score(s)
        rows.extend(data)
        audits.append(audit)
    frame=pd.DataFrame(rows)
    write_jsonl(OUT/'targets.jsonl',rows)
    write_jsonl(OUT/'assignments_costs.jsonl',audits)
    from experiments.figures import ci, plt, save
    summary=[]
    for split,g in frame.groupby('split'):
        mean,lo,hi=ci(g,'gain','session')
        summary.append(dict(split=split, recordings=g.session.nunique(),targets=len(g),raw=g.raw.mean(),
                            separated=g.arraydps.mean(), mean_gain=mean,ci_low=lo,ci_high=hi,
                            positive=int((g.gain>0).sum()),negative=int((g.gain<0).sum()),
                            minus5ms=g.gain_minus5ms.mean(),plus5ms=g.gain_plus5ms.mean()))
    fig,axes=plt.subplots(1,2,figsize=(7.15,2.8),sharey=True,layout='constrained')
    test=frame[frame.split=='eval']
    for ax,field,label in zip(axes,['nearest_azimuth_gap_degrees','distance_m'],
                              ['Nearest source azimuth gap (degrees)','Target distance from array (m)']):
        ax.axhline(0,color='.43',lw=.9,ls='--')
        for n,color,marker in [(2,'#0072B2','o'),(3,'#D55E00','^'),(4,'#009E73','s')]:
            group=test[test.source_count==n]
            ax.scatter(group[field],group.gain,s=31,facecolors='none',edgecolors=color,
                       marker=marker,label=f'{n} sources')
        ax.set_xlabel(label)
    axes[0].set_ylabel('Change in extended STOI')
    axes[1].legend(frameon=False,fontsize=7,loc='best')
    save(fig,'locata_spatial_recovery','Change in extended STOI from reference microphone 0 after a single 400-step ArrayDPS run with four microphones. Each marker is one playback target in a LOCATA Task 2 evaluation recording. Target matching uses the reference signals for scoring. Co-located points may coincide. Dry-source registration uses the released voice activity label shifts. Angles describe the physical scene. Positive values indicate a higher objective intelligibility score. Markers within a recording are dependent.',test)
    (OUT/'summary.json').write_text(json.dumps(dict(summary=summary, runner_sha256=digest(__file__),
        protocol_sha256=digest(OUT/'protocol.json'),config_sha256=digest(CONFIG),pystoi=importlib.metadata.version('pystoi'),
        native_sample_rate=48000, eval_max_registration_edge_residual_ms=test.max_edge_residual_samples.max()/48,
        scored_waveforms='reference-microphone source images; playback references; per-recording eSTOI assignment',
        original_benchmark=False),indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
