"""MCA Eqs.10--13 over saved author spatial posteriors and measured NSD.

Window shifts of 45 seconds are 2812.5 native 16-ms hops. Keep exact sample
coordinates instead of rounding the shift. Midpoint-bounded STFT decision cells
and piecewise-constant NSD decision cells are an explicit local alignment choice;
the paper does not publish that convention. No claim of complete SI-SSD is made.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from evaluation.io import digest, read_jsonl, write_jsonl
from .session_nsd import binary_segments


def sample_times(seconds, rate):
    values = np.asarray(seconds)*rate
    rounded = np.rint(values)
    if not np.isfinite(values).all() or np.max(np.abs(values-rounded), initial=0) > 1e-5:
        raise ValueError('Timestamps are not on the original sample grid')
    return rounded.astype(np.int64)


def combine_windows(windows, duration_samples, nsd_boundaries):
    """Frequency mean commutes with linear overlap mean; never average decisions.

    Windows have posterior[S,T], cell_edges[T+1], start/end integer samples.
    The returned grid is their exact common partition, also containing NSD edges.
    """
    if not windows or duration_samples <= 0:
        raise ValueError('No positive-duration windows')
    S = windows[0]['posterior'].shape[0]
    boundaries = [np.array([0, duration_samples]), np.asarray(nsd_boundaries)]
    for w in windows:
        edges = np.asarray(w['cell_edges'])
        posterior = np.asarray(w['posterior'])
        if posterior.shape != (S, len(edges)-1) or not np.all(np.diff(edges) > 0):
            raise ValueError('Window shapes/grid disagree')
        if not np.isfinite(posterior).all() or np.any((posterior < 0) | (posterior > 1)):
            raise ValueError('Need probabilities before thresholding')
        if edges[0] > w['start'] or edges[-1] < w['end']:
            raise ValueError('Native decision cells do not cover the window')
        boundaries.extend([edges[(edges > w['start']) & (edges < w['end'])],
                           np.array([w['start'], w['end']])])
    boundaries = np.unique(np.concatenate(boundaries))
    boundaries = boundaries[(boundaries >= 0) & (boundaries <= duration_samples)]
    midpoints = (boundaries[:-1]+boundaries[1:])/2
    sums = np.zeros((S, len(midpoints)), np.float64)
    counts = np.zeros(len(midpoints), np.int32)
    for w in windows:
        valid = (midpoints >= w['start']) & (midpoints < w['end'])
        index = np.searchsorted(w['cell_edges'], midpoints[valid], side='right')-1
        sums[:, valid] += w['posterior'][:, index]
        counts[valid] += 1
    if not counts.all():
        raise ValueError('Uncovered spatial timeline')
    return boundaries, sums/counts, counts


def gate_overlap(spatial, nsd, spatial_threshold=.2, nsd_threshold=.5):
    if spatial.ndim != 2 or nsd.ndim != 2 or spatial.shape[1] != nsd.shape[1]:
        raise ValueError('Only time must match; speaker IDs need not match')
    for values in [spatial, nsd]:
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError('Need finite probabilities')
    spatial_activity = spatial > spatial_threshold
    overlap = (nsd > nsd_threshold).sum(axis=0) > 1
    return spatial_activity, overlap, spatial_activity & ~overlap[None]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--spatial', required=True)
    p.add_argument('--nsd', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    begin = time.perf_counter()
    spatial_root, nsd_root = Path(a.spatial), Path(a.nsd)
    sm = json.loads((spatial_root/'run.json').read_text())
    nm = json.loads((nsd_root/'summary.json').read_text())
    pred = nm['prediction']
    if any(sm[key] != pred[key] for key in ['dataset','session','recording','conditioning']):
        raise ValueError('Mismatched input provenance')
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    sessions = [s for s in read_jsonl('results/manifests/sessions.jsonl')
                if (s['dataset'],s['session']) == (sm['dataset'],sm['session'])]
    rec = next(r for r in sessions[0]['recordings'] if r['recording'] == sm['recording'])
    rate = rec['sample_rate']
    duration = int(sample_times(rec['duration'], rate))
    nsd = np.load(nsd_root/'stitched.npz')
    nsd_edges = sample_times(nsd['boundaries_seconds'], rate)
    windows = []
    source_hashes = {}
    for row in sm['windows']:
        path = Path(row['path'])
        if digest(path) != row['sha256']:
            raise ValueError('Spatial mask hash changed')
        source_hashes[str(path)] = row['sha256']
        data = np.load(path)
        # Last cACGMM class is noise, explicitly excluded from speaker decisions.
        masks = data['masks']
        if masks.shape[0] != len(sm['speakers'])+1:
            raise ValueError('Unexpected noise/source class mapping')
        centers = sample_times((data['frame_support_start']+data['frame_support_end'])/2, rate)
        step = row['stft_shift']
        if not np.all(np.diff(centers) == step) or step % 2:
            raise ValueError('Unexpected native STFT grid')
        edges = np.concatenate([centers-step//2, [centers[-1]+step//2]])
        windows.append(dict(posterior=masks[:-1].mean(axis=-1, dtype=np.float64),
            cell_edges=edges, start=int(sample_times(row['start'],rate)), end=int(sample_times(row['end'],rate))))
    boundaries, spatial, coverage = combine_windows(windows, duration, nsd_edges)
    midpoints = (boundaries[:-1]+boundaries[1:])/2
    nsd_supported = (midpoints >= nsd_edges[0]) & (midpoints < nsd_edges[-1])
    nsd_at = np.full((len(nm['speakers']), len(midpoints)), np.nan)
    ni = np.searchsorted(nsd_edges, midpoints[nsd_supported], side='right')-1
    nsd_at[:, nsd_supported] = nsd['activity'][:, ni]
    spatial_activity = spatial > .2
    overlap = np.zeros(len(midpoints), dtype=bool)
    clean = np.zeros_like(spatial_activity)
    _, overlap[nsd_supported], clean[:, nsd_supported] = gate_overlap(spatial[:, nsd_supported], nsd_at[:, nsd_supported])
    # No NSD at the short snip_edges tail: exclude it, do not call it clean.
    times = boundaries/rate
    np.savez_compressed(out/'priors.npz', boundaries_samples=boundaries, spatial_probability=spatial,
        window_coverage=coverage, nsd_probability=nsd_at, nsd_supported=nsd_supported,
        spatial_activity=spatial_activity, nsd_overlap=overlap, clean_activity=clean)
    profile = dict(spatial_threshold=.2, nsd_threshold=.5, nsd_threshold_source='fixed local diagnostic, not paper-reported',
        alignment='Native STFT centers +/-8ms, clipped to actual window; NSD n*10ms decision intervals; exact sample partition',
        alignment_status='Paper does not specify decision cells or half-hop window alignment; qualified reconstruction',
        frequency_reduction='Mean posterior BEFORE threshold; commuted with linear overlap mean',
        noise_class='last cACGMM class excluded', missing_nsd='Excluded from adaptation prior; never assumed clean',
        limitations=['Author guided cACGMM component, not complete SI-SSD iteration/reclustering',
            'NSD uses SC checkpoint tensors and qualified long-session adapter, not verified independent RTM',
            'Clean prior is an adaptation input; deliberately suppresses overlap, not a complete diarization output'])
    base = dict(dataset=sm['dataset'], session=sm['session'], recording=sm['recording'],
        status='completed', run_id=str(out), conditioning=sm['conditioning'], profile=profile,
        experiment_profile='MCA Eq10-13 component diagnostic; not full MCA or complete SI-SSD',
        runtime_seconds=time.perf_counter()-begin,
        checkpoint_sha256=pred['checkpoint_sha256'])
    for name, activity in [('frequency_mean',spatial_activity),('clean_prior',clean)]:
        write_jsonl(out/f'{name}_predictions.jsonl', [dict(base, baseline=f'MCA_{name}_qualified_component',
                    segments=binary_segments(activity,sm['speakers'],times))])
    clean_segments = binary_segments(clean,sm['speakers'],times)
    prior = dict(dataset=sm['dataset'], session=sm['session'], recording=sm['recording'],
        conditioning=sm['conditioning'], segments=clean_segments,
        provenance=dict(algorithm='MCA Eq10-13 qualified temporal assembly', profile=profile,
                        source_path=str(out/'priors.npz'), source_sha256=digest(out/'priors.npz')))
    (out/'clean_prior.json').write_text(json.dumps(prior,indent=2))
    widths = np.diff(times)
    summary = dict(**base, speakers=sm['speakers'], nsd_speakers=nm['speakers'], duration_seconds=rec['duration'],
        nsd_unobserved_seconds=float(widths[~nsd_supported].sum()),
        nsd_overlap_seconds=float(widths[overlap].sum()),
        spatial_speaker_seconds=float((spatial_activity*widths).sum()),
        clean_speaker_seconds=float((clean*widths).sum()),
        source_hashes=dict(source_hashes, spatial_metadata=digest(spatial_root/'run.json'),
            nsd_metadata=digest(nsd_root/'summary.json'), nsd_output=digest(nsd_root/'stitched.npz'), code=digest(__file__)))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in ('source_hashes','profile')}),flush=True)


if __name__ == '__main__':
    main()
