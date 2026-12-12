"""Locate repeated target playback across disturbance conditions using only recorded microphone audio."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

from verify_phase_rsl_test_conditions import base, read, root, sha


# 20 ms feature hop, 3.5 s non-overlapping queries. Fit the offset with odd-numbered
# blocks on mic 1. Confirm its generalization on even-numbered blocks on mic 4.
width = 175
hop_seconds = 0.020
lag_tolerance = 5


def bands(pcm, mic):
    audio = signal.resample_poly(pcm[:, mic].astype('float32'), 1, 6)
    freq, _, spectrum = signal.spectrogram(audio, 8000, window='hann', nperseg=320, noverlap=160,
                                           scaling='spectrum', mode='psd')
    edges = np.geomspace(100, 3600, 22)
    log_spectrum = np.stack([10*np.log10(1.e-6+spectrum[(freq>=low)&(freq<high)].mean(axis=0))
                             for low, high in zip(edges[:-1], edges[1:])])
    return (log_spectrum-log_spectrum.mean(axis=1, keepdims=True))/log_spectrum.std(axis=1, keepdims=True).clip(.01)


def best_offsets(reference, target, parity):
    kernel = np.ones(width)
    energy = signal.fftconvolve(np.square(target).sum(axis=0), kernel, 'valid')
    means = signal.fftconvolve(target, kernel[None, :], mode='valid', axes=1)
    centered_energy = np.maximum(energy-np.square(means).sum(axis=0)/width, 1.e-6)
    records = []
    for start in range(parity*width, reference.shape[1]-width+1, 2*width):
        query = reference[:, start:start+width]
        query = query-query.mean(axis=1, keepdims=True)
        norm = np.sqrt(np.square(query).sum()*centered_energy)
        correlation = signal.correlate(target, query, 'valid', method='fft')[0]/np.maximum(norm,1.e-10)
        peak = int(np.argmax(correlation))
        records.append(dict(reference_start=start,peak_lag=peak-start,peak=float(correlation[peak])))
    return records


def fit_offset(records):
    if not records:
        return None, 0
    # Use only the location of the spectral peak. No model predictions or paper scores enter the fit.
    offsets = np.array([r['peak_lag'] for r in records if r['peak'] >= .60],dtype=int)
    if not len(offsets):
        return None, 0
    distances = np.abs(offsets[:, None]-offsets)
    support = (distances <= lag_tolerance).sum(axis=1)
    group = offsets[distances[int(np.argmax(support))] <= lag_tolerance]
    return int(np.rint(np.median(group))), len(group)


def locate(source_files, distance, angle):
    files = sorted(source_files, key=lambda r:r['condition'])
    assert [r['condition'] for r in files] == [1,2,3,4]
    features = []
    hashes = []
    for item in files:
        path = root/'data/rsl2019-origin'/item['recording']
        digest = sha(path)
        assert digest == item['audio_sha256']
        rate, pcm = wavfile.read(path, mmap=True)
        assert rate==48000 and pcm.dtype==np.int16 and pcm.shape[1]==6
        features.append([bands(pcm, mic) for mic in (1,4)])
        hashes.append(digest)
    comparisons = []
    for index in range(1,4):
        fit = best_offsets(features[0][0], features[index][0], 1)
        check = best_offsets(features[0][1], features[index][1], 0)
        shift, n_fit = fit_offset(fit)
        matched = [r for r in check if shift is not None and r['peak']>=.60 and abs(r['peak_lag']-shift)<=lag_tolerance]
        comparisons.append(dict(condition=index+1,lag_seconds=None if shift is None else shift*hop_seconds,
                                fit_support=n_fit,fit_windows=len(fit),heldout_support=len(matched),heldout_windows=len(check),
                                confirmed_reference_intervals_seconds=[[r['reference_start']*hop_seconds,(r['reference_start']+width)*hop_seconds] for r in matched],
                                fit=fit,heldout=check))
    return dict(distance_cm=distance,azimuth_deg=angle,files=[r['recording'] for r in files],
                raw_sha256=hashes,comparisons=comparisons)


def main(full):
    inputs = base/'evidence/inputs'
    source = inputs/'phase-rsl-test-recording-conditions.json'
    corpus = [r for r in read(source)['per_recording'] if r['mode']==0]
    manifest = root/'data/rsl2019-origin/manifest.json'
    release = read(manifest)
    assert release['archive_sha256'] == read(source)['rsl_archive_sha256']
    expected = {Path(r['member']).name:r['sha256'] for r in release['files']}
    assert expected.keys() == {r['recording'] for r in corpus}
    for row in corpus:
        row['audio_sha256'] = expected[row['recording']]
    groups = sorted({(r['distance_cm'],r['azimuth_deg']) for r in corpus})
    assert len(corpus)==80 and len(groups)==20 and groups[0]==(100,0)
    pilot = inputs/'phase-rsl-cross-condition-playback-pilot.json'
    rows = []
    for key in groups if full else groups[:1]:
        raw = [r for r in corpus if (r['distance_cm'],r['azimuth_deg'])==key]
        if full and key==groups[0]:
            previous = read(pilot)
            assert previous['program_sha256']==sha(Path(__file__)) and previous['reference_sha256']==sha(source)
            row, = previous['groups']
            assert row['raw_sha256']==[sha(root/'data/rsl2019-origin'/name) for name in row['files']]
        else:
            row = locate(raw, *key)
        rows.append(row)
        print(key, [(p['lag_seconds'], p['heldout_support']) for p in row['comparisons']], flush=True)
    counts = Counter()
    for row in rows:
        for p in row['comparisons']:
            counts['pairs'] += 1
            counts['validated_in_three_or_more_disjoint_windows'] += p['fit_support']>=3 and p['heldout_support']>=3
            counts['heldout_supported_blocks'] += p['heldout_support']
            counts['heldout_blocks'] += p['heldout_windows']
    result = dict(archive_manifest_sha256=sha(manifest),program_sha256=sha(Path(__file__)),reference_sha256=sha(source),groups=rows,counts=dict(counts),
                  feature_hop_seconds=hop_seconds,query_seconds=width*hop_seconds,tolerance_seconds=lag_tolerance*hop_seconds,
                  minimum_spectral_correlation=.60,fit_microphone=1,heldout_microphone=4,
                  scope='Shared playback intervals established acoustically from the no-disturbance recording. '
                        'The source activity mask, absolute onset of each utterance, and Table 1 evaluation roster remain unverified.')
    out = inputs/'phase-rsl-cross-condition-playback.json' if full else pilot
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full', action='store_true')
    main(p.parse_args().full)
